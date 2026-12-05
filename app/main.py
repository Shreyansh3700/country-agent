"""FastAPI service: GET /, GET /health, POST /ask.

`create_app()` builds the app; tests pass their own settings and graph to it.
`app` at module level is what uvicorn serves.
"""
import asyncio
import ipaddress
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

from app.config import Settings, get_settings
from app.graph.builder import build_graph
from app.llm import OpenAILLM
from app.logging_setup import log, request_id_var, setup_logging
from app.schemas import AskRequest, AskResponse
from app.tools.countries_client import CountriesClient

logger = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
# The app: scripts and styles from our own files only, no inline code.
APP_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
# Swagger UI (/docs) loads its bundle from a CDN and starts with an inline script.
DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' https://cdn.jsdelivr.net; img-src 'self' data: https://fastapi.tiangolo.com; "
    "base-uri 'none'; frame-ancestors 'none'"
)


def _valid_ip(value: str) -> str | None:
    try:
        return str(ipaddress.ip_address(value.strip()))
    except ValueError:
        return None


def client_ip_resolver(trusted_proxy_hops: int = 0, client_ip_header: str = ""):
    """Return a slowapi key function that finds the real client IP.

    Two modes, chosen by settings:
    - `client_ip_header` (e.g. cf-connecting-ip on Render, which runs behind Cloudflare):
      the edge proxy OVERWRITES this header with the address it saw, so a client cannot forge
      it. Use it when it holds one valid IP, else the socket IP. X-Forwarded-For is never read.
    - `trusted_proxy_hops` (other hosts): each trusted proxy appends the address it saw to
      X-Forwarded-For, so the real client is the entry `hops` places from the END. Entries
      further left come from the client and can be forged, which is why uvicorn's
      `--forwarded-allow-ips='*'` (leftmost entry) let a rotating header bypass the limit.
    With neither set, the socket IP is used.
    """
    header = client_ip_header.strip().lower()

    def key(request: Request) -> str:
        socket_ip = request.client.host if request.client else "unknown"
        if header:
            return _valid_ip(request.headers.get(header, "")) or socket_ip
        if trusted_proxy_hops <= 0:
            return socket_ip
        chain = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if len(chain) >= trusted_proxy_hops:
            return chain[-trusted_proxy_hops]
        return socket_ip
    return key


def rate_limited(_request: Request, exc: Exception) -> Response:
    """429 with Retry-After, in the same {"detail": ...} shape as other errors."""
    retry_after = 60
    limit = getattr(getattr(exc, "limit", None), "limit", None)
    if limit is not None:
        retry_after = int(limit.get_expiry())
    return JSONResponse(
        status_code=429,
        content={"detail": f"Too many requests ({getattr(exc, 'detail', 'rate limit')}). "
                           f"Try again in {retry_after} seconds."},
        headers={"Retry-After": str(retry_after)},
    )


def create_app(settings: Settings | None = None, graph: Any = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    limiter = Limiter(
        key_func=client_ip_resolver(settings.trusted_proxy_hops, settings.client_ip_header),
        default_limits=[],
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = None
        if graph is None:
            client = CountriesClient(
                base_url=settings.countries_api_base,
                timeout=settings.http_timeout_seconds,
                max_retries=settings.http_max_retries,
                cache_ttl=settings.cache_ttl_seconds,
                negative_ttl=settings.negative_cache_ttl_seconds,
                breaker_threshold=settings.breaker_failure_threshold,
                breaker_reset=settings.breaker_reset_seconds,
            )
            app.state.graph = build_graph(OpenAILLM(settings), client, settings.data_as_of)
        else:
            app.state.graph = graph
        yield
        if client is not None:
            await client.aclose()

    docs = settings.enable_docs
    app = FastAPI(
        title="Country Information Agent",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limited)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = request.headers.get("x-request-id", "")
        # Echo a caller's id only if it is short and safe; otherwise make our own.
        rid = incoming if REQUEST_ID_RE.match(incoming) else uuid.uuid4().hex[:12]
        token = request_id_var.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["x-request-id"] = rid
            for name, value in SECURITY_HEADERS.items():
                response.headers.setdefault(name, value)
            csp = DOCS_CSP if request.url.path.startswith("/docs") else APP_CSP
            response.headers.setdefault("Content-Security-Policy", csp)
            # Logged before the reset below, so the line carries the request id.
            log(logger, "request", method=request.method, path=request.url.path,
                status=response.status_code, ms=round((time.perf_counter() - start) * 1000))
            return response
        finally:
            request_id_var.reset(token)

    @app.api_route("/health", methods=["GET", "HEAD"])
    async def health():
        return {"status": "ok", "llm_configured": bool(settings.openai_api_key)}

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.api_route("/", methods=["GET", "HEAD"])
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.post("/ask", response_model=AskResponse)
    @limiter.limit(settings.rate_limit)
    # One shared bucket for all clients: the per-IP limit alone is only a speed bump
    # against someone with many IPs. This one caps total OpenAI spend.
    @limiter.limit(settings.global_rate_limit, key_func=lambda: "global")
    async def ask(request: Request, body: AskRequest) -> Response | AskResponse:  # noqa: ARG001 (slowapi needs request)
        question = body.question.strip()
        rid = request_id_var.get()
        if not question:
            return AskResponse(answer="Please type a question.", status="clarify", request_id=rid)
        if len(question) > settings.max_question_length:
            return JSONResponse(
                status_code=422,
                content={"detail": f"Question is longer than {settings.max_question_length} characters."},
            )
        try:
            # One deadline for the whole graph: LLM retries + HTTP retries must not hang a request.
            state = await asyncio.wait_for(
                app.state.graph.ainvoke({"question": question, "context": body.context}),
                timeout=settings.request_timeout_seconds,
            )
        except TimeoutError:
            logger.error("graph timed out")
            return AskResponse(
                answer="That took too long. Please try again in a moment.",
                status="error", request_id=rid,
            )
        except Exception:
            logger.exception("graph failed")
            return AskResponse(
                answer="Something went wrong on our side. Please try again.",
                status="error", request_id=rid,
            )
        return AskResponse(
            answer=state.get("answer", ""),
            status=state.get("status", "error"),
            countries=list(state.get("facts", {})),
            fields=state.get("fields", []),
            data=state.get("facts", {}),
            request_id=rid,
        )

    return app


app = create_app()
