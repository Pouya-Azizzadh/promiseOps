"""Payload checks that need no database: parsing, checksum, schema, key uniqueness, order completeness."""

from __future__ import annotations

import json
import re
from datetime import datetime

from pydantic import ValidationError

from ..contracts import Batch, digest, instant
from .errors import BatchRejected

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PRIMARY_KEYS = {
    "customers": ("customer_id",),
    "sellers": ("seller_id",),
    "products": ("product_id",),
    "orders": ("order_id",),
    "items": ("order_id", "item_id"),
    "payments": ("order_id", "sequence"),
    "outcomes": ("order_id",),
}


def summarize_validation_error(exc: ValidationError, limit: int = 5) -> str:
    """Field locations and error types only; values never appear."""
    errors = exc.errors(include_url=False, include_context=False, include_input=False)
    shown = [
        f"{'.'.join(str(part) for part in err['loc']) or 'batch'}: {err['type']}" for err in errors[:limit]
    ]
    more = f" (+{len(errors) - limit} more)" if len(errors) > limit else ""
    return f"schema validation failed: {'; '.join(shown)}{more}"


def parse_payload(payload) -> dict:
    """Turn bytes/str/dict/Batch into a plain dict."""
    if isinstance(payload, (bytes, bytearray, str)):
        try:
            payload = json.loads(payload)
        except ValueError as exc:  # JSONDecodeError and UnicodeDecodeError
            detail = f" ({exc.msg} at char {exc.pos})" if isinstance(exc, json.JSONDecodeError) else ""
            raise BatchRejected(f"payload is not valid JSON{detail}") from None
    elif isinstance(payload, Batch):
        payload = payload.model_dump(mode="json", exclude_unset=True)
    if not isinstance(payload, dict):
        raise BatchRejected("payload must be a JSON object")
    return payload


def parse_as_of(as_of: str | datetime) -> datetime:
    try:
        return instant(as_of)
    except (ValueError, TypeError) as exc:
        raise BatchRejected(f"as_of is not a timezone-aware timestamp ({type(exc).__name__})") from None


def verify_checksum(raw: dict, expected_sha256: str) -> str:
    """Return the canonical digest of `raw`, which must equal `expected_sha256`."""
    if not isinstance(expected_sha256, str) or not _SHA256.fullmatch(expected_sha256):
        raise BatchRejected("expected_sha256 must be a lowercase SHA256 hex digest")
    try:
        actual = digest(raw)
    except (ValueError, TypeError) as exc:  # NaN/Infinity or values JSON cannot hold
        raise BatchRejected(f"payload cannot be canonicalised ({type(exc).__name__})") from None
    if actual != expected_sha256:
        raise BatchRejected(f"SHA256 mismatch: expected {expected_sha256}, got {actual}")
    return actual


def parse_batch(raw: dict) -> Batch:
    try:
        return Batch.model_validate(raw)
    except ValidationError as exc:
        raise BatchRejected(summarize_validation_error(exc)) from None


def check_keys(data: dict) -> None:
    """No duplicate primary key inside any table of the batch."""
    for table, keys in _PRIMARY_KEYS.items():
        seen = set()
        for row in data[table]:
            key = tuple(row[name] for name in keys)
            if key in seen:
                raise BatchRejected(f"duplicate {table} key: {key}")
            seen.add(key)


def check_complete_orders(batch: Batch, data: dict) -> None:
    """An orders batch carries every item and payment of its orders and nothing for other orders."""
    if batch.kind != "orders":
        return
    order_ids = {row["order_id"] for row in data["orders"]}
    for table in ("items", "payments"):
        covered = set()
        for row in data[table]:
            if row["order_id"] not in order_ids:
                raise BatchRejected(f"{table} references an order outside this batch")
            covered.add(row["order_id"])
        if covered != order_ids:
            raise BatchRejected(f"each order needs at least one {table} row")


def check_published(batch: Batch, cutoff: datetime) -> None:
    if batch.available_at > cutoff:
        raise BatchRejected("batch is not yet available at as_of")
