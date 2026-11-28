"""Batch scoring: rank the newly released orders and keep the top 10% as a priority list."""

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.engine import Connection, Engine

from promiseops.api.bundle import Bundle
from promiseops.api.store import ensure_schema, orders, save_prediction
from promiseops.data import build_features

SCHEMA_VERSION = "1.0"
TOP_FRACTION = 0.1
_log = logging.getLogger("promiseops.scoring")


def cohort_rule(window_hours: float) -> str:
    return (
        f"orders released in the last {window_hours:g} h: approved_at > as_of - {window_hours:g} h "
        "and approved_at <= as_of (newly released orders only; older orders are not counted again)"
    )


def top_k(n: int) -> int:
    """ceil(0.1 * N) in integer arithmetic (0 for an empty cohort)."""
    return -(-n // 10) if n > 0 else 0


def cohort_hash(order_ids) -> str:
    return hashlib.sha256("\n".join(sorted(order_ids)).encode()).hexdigest()


def batch_request_id(model_sha256: str, as_of: datetime, order_id: str) -> str:
    key = f"{model_sha256}|{as_of.astimezone(UTC).isoformat()}|{order_id}"
    return "batch-" + hashlib.sha256(key.encode()).hexdigest()[:40]


def rank_top(scores: dict[str, float], k: int) -> list[dict]:
    """Descending risk, ties by ascending order id."""
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [
        {"rank": i, "order_id": oid, "risk_probability": risk} for i, (oid, risk) in enumerate(ordered, 1)
    ]


def predict_risks(bundle: Bundle, frame: pd.DataFrame) -> np.ndarray:
    """Vectorized Bundle.predict_risk: class-1 probability, clipped to [0, 1], never non-finite."""
    if frame.empty:
        return np.empty(0)
    proba = bundle.model.predict_proba(frame[list(bundle.feature_names)])
    column = list(bundle.model.classes_).index(1)
    risks = np.clip(np.asarray(proba)[:, column].astype(float), 0.0, 1.0)
    if not np.isfinite(risks).all():
        raise ValueError("model returned a non-finite risk")
    return risks


def _bind(conn: Connection, value: datetime) -> datetime:
    value = value.astimezone(UTC)
    return value.replace(tzinfo=None) if conn.dialect.name == "sqlite" else value


def cohort_order_ids(conn: Connection, start: datetime, as_of: datetime) -> list[str]:
    stmt = (
        select(orders.c.order_id)
        .where(orders.c.approved_at > _bind(conn, start), orders.c.approved_at <= _bind(conn, as_of))
        .order_by(orders.c.order_id)
    )
    return [row[0] for row in conn.execute(stmt)]


def data_clock(conn: Connection) -> datetime | None:
    """The company clock the feed itself defines: the newest orders batch released, None before the first."""
    latest = conn.execute(
        text("SELECT max(available_at) FROM ingestion_receipts WHERE kind = 'orders'")
    ).scalar()
    if latest is None:
        return None
    return latest.replace(tzinfo=UTC) if latest.tzinfo is None else latest.astimezone(UTC)


def score_batch(engine: Engine, bundle: Bundle, *, as_of: datetime, window_hours: float = 24) -> dict:
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    if not window_hours > 0:
        raise ValueError("window_hours must be positive")
    as_of = as_of.astimezone(UTC)
    start = as_of - timedelta(hours=window_hours)
    with engine.connect() as conn:
        ids = cohort_order_ids(conn, start, as_of)

    frame = build_features(engine, ids, as_of=as_of.isoformat())
    risks = predict_risks(bundle, frame)
    scores = {oid: float(r) for oid, r in zip(frame["order_id"], risks, strict=True)}

    if scores:
        ensure_schema(engine)
        with engine.begin() as conn:
            for oid, risk in sorted(scores.items()):
                request_id = batch_request_id(bundle.model_sha256, as_of, oid)
                body = json.dumps(
                    {
                        "order_id": oid,
                        "request_id": request_id,
                        "risk_probability": risk,
                        "model_version": bundle.model_version,
                    },
                    separators=(",", ":"),
                )
                save_prediction(
                    conn,
                    request_id=request_id,
                    order_id=oid,
                    response_json=body,
                    model_version=bundle.model_version,
                    model_sha256=bundle.model_sha256,
                    risk_probability=risk,
                    as_of=as_of,
                    source="batch",
                )

    n = len(scores)
    result = {
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of.isoformat(),
        "window_start": start.isoformat(),
        "cohort": {"rule": cohort_rule(window_hours), "size": len(ids), "hash": cohort_hash(ids)},
        "model_version": bundle.model_version,
        "model_sha256": bundle.model_sha256,
        "scored": n,
        "k": top_k(n),
        "top": rank_top(scores, top_k(n)),
    }
    _log.info(
        "batch scored",
        extra={"event": "batch_scored", "model_version": bundle.model_version},
    )
    return result
