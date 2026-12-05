"""Structured JSON logging with a per-request id."""
import json
import logging
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", request_id_var.get()),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


_base_factory = logging.getLogRecordFactory()


def _record_with_request_id(*args, **kwargs) -> logging.LogRecord:
    # Stamp the id when the record is CREATED. Reading the context var in the formatter
    # is wrong for any handler that formats later (queue, buffer, async), when the
    # request context is already gone.
    record = _base_factory(*args, **kwargs)
    record.request_id = request_id_var.get()
    return record


def setup_logging(level: str = "INFO") -> None:
    logging.setLogRecordFactory(_record_with_request_id)
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    handler._app_json = True  # type: ignore[attr-defined]
    # Replace only our own handler, so calling this twice does not duplicate lines
    # and handlers added by others (uvicorn, test capture) stay.
    root.handlers = [h for h in root.handlers if not getattr(h, "_app_json", False)] + [handler]
    # Third-party libraries log at WARNING only: they can leak URLs and headers, and their
    # logger names change between versions (the OpenAI SDK logs as "httpx2"), so an
    # allow-list for our own code is safer than a block-list of theirs.
    root.setLevel(logging.WARNING)
    logging.getLogger("app").setLevel(level)


def log(logger: logging.Logger, msg: str, **fields) -> None:
    logger.info(msg, extra={"extra_fields": fields})
