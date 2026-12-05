"""Async client for a public country API (countries.dev).

Why not restcountries.com/v3.1? That endpoint was shut down and now answers every
request with "This API version has been deprecated". countries.dev needs no key and has
the same data. Its response shape differs, so `normalize()` converts each record into
one internal shape (the one in `fields.py`). To change provider, change only this file.

Resilience, all per process:
- retries with backoff and a timeout on every call
- TTL cache, plus a short negative cache for names that do not exist
- single-flight: concurrent requests for the same name share one upstream call
- circuit breaker: after N consecutive failures, fail fast for a while
"""
import asyncio
import functools
import logging
import re
import time
from typing import Any
from urllib.parse import quote

import httpx
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

# Names the provider's (often older, ISO-style) names do not match. Value is an alpha-3 code.
ALIASES = {
    "usa": "usa", "us": "usa", "america": "usa", "united states": "usa",
    "uk": "gbr", "britain": "gbr", "great britain": "gbr", "england": "gbr",
    "united kingdom": "gbr",
    "uae": "are", "south korea": "kor", "north korea": "prk", "russia": "rus",
    "vietnam": "vnm", "iran": "irn", "syria": "syr", "laos": "lao", "bolivia": "bol",
    "venezuela": "ven", "tanzania": "tza", "moldova": "mda", "czech republic": "cze",
    "czechia": "cze", "macedonia": "mkd", "north macedonia": "mkd",
    "turkey": "tur", "türkiye": "tur", "turkiye": "tur",
    "ivory coast": "civ", "côte d'ivoire": "civ", "cote d'ivoire": "civ",
    "republic of the congo": "cog", "congo-brazzaville": "cog",
    "democratic republic of the congo": "cod", "dr congo": "cod", "drc": "cod",
    "congo-kinshasa": "cod",
    # Renamed countries: the provider still uses the old name (or the reverse).
    "eswatini": "swz", "swaziland": "swz",
    "cape verde": "cpv", "cabo verde": "cpv",
    "timor-leste": "tls", "east timor": "tls",
}

# Provider names that are out of date, by alpha-3 code. Only real renames belong here
# (Swaziland became Eswatini in 2018); "Cabo Verde" and ISO long forms are current.
CURRENT_NAMES = {"SWZ": "Eswatini"}

# Identifies the client to the provider; some bot rules block generic user agents.
USER_AGENT = "country-info-agent/1.0 (httpx)"
# How long to wait before retrying the code-to-name map after it failed to load.
CODE_MAP_RETRY_SECONDS = 60
# Letters (any script), spaces and the punctuation real names use ("Tanzania, United Republic of").
_ALLOWED_NAME = re.compile(r"^[\w .,'()-]+$")


class CountryNotFound(Exception):
    pass


class AmbiguousCountry(Exception):
    def __init__(self, name: str, candidates: list[str]):
        super().__init__(name)
        self.name = name
        self.candidates = candidates


class UpstreamError(Exception):
    """The API is down, slow, returned bad data, or the circuit is open."""


class _Retryable(Exception):
    pass


class CircuitBreaker:
    """Open after `threshold` consecutive failures; fail fast until `reset_after` passes.

    After that one call is let through (half-open). Success closes the circuit,
    another failure opens it again.
    """

    def __init__(self, threshold: int = 5, reset_after: float = 30.0):
        self._threshold = threshold
        self._reset_after = reset_after
        self._failures = 0
        self._open_until = 0.0

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self._open_until

    def success(self) -> None:
        self._failures = 0
        self._open_until = 0.0

    def failure(self) -> None:
        self._failures += 1
        if self._failures >= self._threshold:
            self._open_until = time.monotonic() + self._reset_after
            logger.warning("circuit opened for %.0fs after %d failures",
                           self._reset_after, self._failures)


def normalize(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert a provider record to the internal shape read by tools/fields.py."""
    capital = raw.get("capital")
    svg = (raw.get("flags") or {}).get("svg")
    calling = (raw.get("callingCodes") or [None])[0]
    codes = (raw.get("alpha2Code"), raw.get("alpha3Code"), raw.get("cioc"))
    provider_name = raw.get("name") or ""
    name = CURRENT_NAMES.get(raw.get("alpha3Code") or "", provider_name)
    return {
        "name": {"common": name},
        # The provider's own name stays matchable ("Swaziland" still finds Eswatini).
        "altSpellings": [c for c in (*codes, provider_name if name != provider_name else None) if c],
        "population": raw.get("population"),
        "area": raw.get("area"),
        "region": raw.get("region"),
        "subregion": raw.get("subregion"),
        "borders": raw.get("borders"),
        "timezones": raw.get("timezones"),
        "capital": [capital] if capital else None,
        "currencies": {
            c.get("code") or c.get("name", "?"): {"name": c.get("name"), "symbol": c.get("symbol")}
            for c in (raw.get("currencies") or [])
        },
        "languages": {
            (lang.get("iso639_2") or lang.get("name", "?")): lang.get("name")
            for lang in (raw.get("languages") or [])
        },
        "flag": raw.get("flag"),
        "flags": {"svg": svg} if svg else {},
        "idd": {"root": f"+{calling}", "suffixes": []} if calling else {},
    }


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _names(rec: dict[str, Any]) -> set[str]:
    vals = {(rec.get("name") or {}).get("common", "")}
    vals.update(rec.get("altSpellings") or [])
    return {v.casefold() for v in vals if v}


def _base_name(rec: dict[str, Any]) -> str:
    """'Congo (Democratic Republic of the)' -> 'congo'."""
    return re.sub(r"\s*\(.*\)\s*$", "", rec["name"]["common"]).casefold()


class CountriesClient:
    def __init__(
        self,
        base_url: str = "https://countries.dev",
        timeout: float = 8.0,
        max_retries: int = 3,
        cache_ttl: int = 3600,
        negative_ttl: int = 300,
        breaker_threshold: int = 5,
        breaker_reset: float = 30.0,
        http: httpx.AsyncClient | None = None,
    ):
        self._base = base_url.rstrip("/")
        self._retries = max_retries
        self._ttl = cache_ttl
        self._negative_ttl = negative_ttl
        self._http = http or httpx.AsyncClient(
            timeout=timeout, follow_redirects=True, headers={"User-Agent": USER_AGENT}
        )
        # key -> (expires_at, record); record None means "known not to exist".
        self._cache: dict[str, tuple[float, dict[str, Any] | None]] = {}
        self._inflight: dict[str, asyncio.Future] = {}
        self._breaker = CircuitBreaker(breaker_threshold, breaker_reset)
        self._code_names: dict[str, str] = {}
        self._code_names_until = 0.0
        self._code_lock = asyncio.Lock()

    async def aclose(self) -> None:
        await self._http.aclose()

    # ---- HTTP -------------------------------------------------------------

    async def _get(self, path: str) -> list[dict] | None:
        """GET with retries. Returns None on 404. Raises UpstreamError on failure."""
        if self._breaker.is_open:
            raise UpstreamError("circuit open")
        try:
            data = await self._get_with_retries(f"{self._base}{path}")
        except UpstreamError:
            self._breaker.failure()
            raise
        self._breaker.success()
        return data

    async def _get_with_retries(self, url: str) -> list[dict] | None:
        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self._retries),
                wait=wait_exponential(multiplier=0.3, max=3),
                retry=retry_if_exception_type(_Retryable),
                reraise=True,
            ):
                with attempt:
                    return await self._get_once(url)
        except _Retryable as exc:
            logger.warning("countries api failed after retries: %s", exc)
            raise UpstreamError(str(exc)) from exc
        return None  # pragma: no cover  (tenacity always returns or raises)

    async def _get_once(self, url: str) -> list[dict] | None:
        try:
            resp = await self._http.get(url)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise _Retryable(str(exc)) from exc
        if resp.status_code == 404:
            return None
        if resp.status_code == 429 or resp.status_code >= 500:
            raise _Retryable(f"status {resp.status_code}")
        if resp.status_code >= 400:
            raise UpstreamError(f"status {resp.status_code}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise UpstreamError("invalid JSON") from exc
        if isinstance(data, dict):
            data = [data]
        # Every real record has a non-empty string "name". An error body or an empty
        # object must not become a blank country.
        if not isinstance(data, list) or not all(
            isinstance(d, dict) and isinstance(d.get("name"), str) and d["name"] for d in data
        ):
            raise UpstreamError("unexpected response shape")
        return data

    # ---- Lookup -----------------------------------------------------------

    async def get_country(self, name: str) -> dict[str, Any]:
        """Return one normalized record. Raise CountryNotFound, AmbiguousCountry or UpstreamError."""
        key = _key(name)
        if not key:
            raise CountryNotFound(name)
        hit = self._cache.get(key)
        if hit and hit[0] > time.monotonic():
            if hit[1] is None:
                raise CountryNotFound(name)
            return hit[1]
        # Single-flight: 100 requests for the same cold name make one upstream call.
        task = self._inflight.get(key)
        if task is None:
            task = asyncio.ensure_future(self._load(name, key))
            self._inflight[key] = task
            task.add_done_callback(functools.partial(self._forget_inflight, key))
        # shield: one caller hitting its deadline must not cancel the load for the others.
        return await asyncio.shield(task)

    def _forget_inflight(self, key: str, _task: asyncio.Future) -> None:
        self._inflight.pop(key, None)

    async def _load(self, name: str, key: str) -> dict[str, Any]:
        try:
            results = await self._lookup(key)
        except CountryNotFound:
            self._cache[key] = (time.monotonic() + self._negative_ttl, None)
            raise CountryNotFound(name) from None
        record = self._pick(name, [normalize(r) for r in results])
        record = await self._resolve_borders(record)
        self._cache[key] = (time.monotonic() + self._ttl, record)
        return record

    async def _lookup(self, key: str) -> list[dict]:
        """Alias or code via /alpha, then name search via /name."""
        code = ALIASES.get(key) or (key if len(key) in (2, 3) and key.isalpha() else None)
        if code:
            results = await self._get(f"/alpha/{code}")
            if results:
                return results
        if not _ALLOWED_NAME.match(key):
            raise CountryNotFound(key)
        results = await self._get(f"/name/{quote(key, safe='')}")
        if not results:
            raise CountryNotFound(key)
        return results

    @staticmethod
    def _pick(name: str, results: list[dict]) -> dict:
        if len(results) == 1:
            return results[0]
        key = _key(name)
        exact = [r for r in results if key in _names(r)]
        if len(exact) == 1:
            # A real ambiguity is another country whose base name IS the query:
            # "Congo" vs "Congo (Democratic Republic of the)". A longer word that only
            # starts with it ("Niger" vs "Nigeria", "Guinea" vs "Guinea-Bissau") is not.
            others = [r["name"]["common"] for r in results
                      if r is not exact[0] and _base_name(r) == key]
            return {**exact[0], "_alternatives": others} if others else exact[0]
        raise AmbiguousCountry(
            name, sorted((r.get("name") or {}).get("common", "?") for r in results)[:5]
        )

    # ---- Border names -----------------------------------------------------

    async def _resolve_borders(self, record: dict[str, Any]) -> dict[str, Any]:
        """Replace alpha-3 border codes with the provider's own country names.

        Without this the LLM would turn "AUT" into "Austria" from memory, which breaks
        the facts-only rule. Unknown codes, or a failed map load, keep the code.
        """
        codes = record.get("borders")
        if not codes:
            return record
        names = await self._get_code_names()
        return {**record, "borders": [names.get(c, c) for c in codes]}

    async def _get_code_names(self) -> dict[str, str]:
        async with self._code_lock:  # one load even when countries are fetched in parallel
            if time.monotonic() < self._code_names_until:
                return self._code_names
            try:
                rows = await self._get("/countries") or []
                self._code_names = {
                    r["alpha3Code"]: CURRENT_NAMES.get(r["alpha3Code"], r["name"])
                    for r in rows if r.get("alpha3Code")
                }
                self._code_names_until = time.monotonic() + self._ttl
            except Exception as exc:  # enrichment only: never fail the answer for it
                logger.warning("border name map unavailable, using codes: %s", exc)
                self._code_names_until = time.monotonic() + CODE_MAP_RETRY_SECONDS
            return self._code_names
