"""Structured JSON logging with an allow-list of extra fields."""

import json
import logging
from datetime import UTC, datetime

EXTRA_FIELDS = ("request_id", "model_version", "route", "event")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for name in EXTRA_FIELDS:
            if hasattr(record, name):
                out[name] = getattr(record, name)
        return json.dumps(out, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("promiseops")
    logger.setLevel(level)
    logger.propagate = False
    if not any(getattr(h, "_promiseops", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        handler._promiseops = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    return logger
