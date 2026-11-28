"""Quarantine of rejected payloads: the original payload plus a short one-line reason."""

from __future__ import annotations

import json
import math

from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from ..contracts import Batch
from .queries import INSERT_QUARANTINE

MAX_REASON = 300


def short_reason(reason: str) -> str:
    """Collapse to one line and cap the length."""
    return " ".join(str(reason).split())[:MAX_REASON]


def describe_db_error(exc: DBAPIError) -> str:
    """Name a database error by class, driver error, constraint and SQLSTATE; never SQL text or values."""
    orig = exc.orig
    parts = [type(orig).__name__]
    constraint = getattr(getattr(orig, "diag", None), "constraint_name", None)
    if constraint:
        parts.append(f"constraint {constraint}")
    sqlstate = getattr(orig, "sqlstate", None)
    if sqlstate:
        parts.append(f"sqlstate {sqlstate}")
    return f"{type(exc).__name__} ({', '.join(parts)})"


def _finite(value):
    """Replace NaN/Infinity (not valid jsonb) with their names so the payload still round-trips as text."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value).replace("inf", "Infinity").replace("nan", "NaN")
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


def _dumps(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)
    except ValueError:
        return json.dumps(_finite(value), ensure_ascii=False, default=str, allow_nan=False)


def payload_text(payload) -> str:
    """JSON text of the original input: kept verbatim when str/bytes hold valid JSON, else serialised."""
    if isinstance(payload, Batch):
        payload = payload.model_dump(mode="json", exclude_unset=True)
    if isinstance(payload, (bytes, bytearray)):
        try:
            payload = bytes(payload).decode()
        except UnicodeDecodeError:
            payload = bytes(payload).decode(errors="replace")
    if isinstance(payload, str):
        try:
            json.loads(payload, parse_constant=_no_constants)
        except ValueError:
            try:
                return _dumps(json.loads(payload))  # valid JSON holding NaN/Infinity
            except ValueError:
                return _dumps(payload)  # not JSON: keep the raw text as a JSON string
        return payload
    return _dumps(payload)


def _no_constants(name):
    raise ValueError(name)


def _batch_id(payload) -> str | None:
    if isinstance(payload, Batch):
        return payload.batch_id[:128]
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            payload = json.loads(payload)
        except ValueError:
            return None
    value = payload.get("batch_id") if isinstance(payload, dict) else None
    return str(value)[:128] if value is not None else None


def store(engine: Engine, payload, reason: str) -> None:
    """Write the rejected payload and reason in their own transaction."""
    params = {
        "batch_id": _batch_id(payload),
        "payload": payload_text(payload),
        "reason": short_reason(reason),
    }
    with engine.begin() as conn:
        conn.execute(text(INSERT_QUARANTINE), params)
