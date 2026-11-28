"""Atomic batch ingestion: lock, replay lookup, rules, dimensions, facts and receipt in one transaction."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import ValidationError
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DataError, IntegrityError

from ..contracts import Batch
from . import quarantine, queries, validate
from .errors import BatchRejected

_DIMENSIONS = ("customers", "sellers", "products")
_FACTS = ("orders", "items", "payments", "outcomes")
_DATA_ERRORS = (BatchRejected, ValidationError, IntegrityError, DataError)


def _engine(connection: Engine | Connection) -> Engine:
    return connection if isinstance(connection, Engine) else connection.engine


@contextmanager
def _transaction(connection: Engine | Connection) -> Iterator[Connection]:
    """One transaction that this call commits or rolls back; a Connection must not already be in one."""
    if isinstance(connection, Engine):
        with connection.begin() as conn:
            yield conn
        return
    if connection.in_transaction():
        raise RuntimeError("ingest_batch needs a connection without an active transaction")
    with connection.begin():
        yield connection


def _reason(exc: Exception) -> str:
    if isinstance(exc, BatchRejected):
        return exc.reason
    if isinstance(exc, ValidationError):
        return validate.summarize_validation_error(exc)
    return quarantine.describe_db_error(exc)


def _check_receipt(db: Connection, batch: Batch, sha: str) -> dict | None:
    """The existing receipt for an exact replay; a rejection if the batch_id carries other content."""
    existing = db.execute(text(queries.SELECT_RECEIPT), {"batch_id": batch.batch_id}).mappings().first()
    if existing is None:
        return None
    if existing["payload_sha256"].strip() != sha or existing["kind"] != batch.kind:
        raise BatchRejected("batch_id already exists with different content")
    return dict(existing)


def _check_orders_new(db: Connection, data: dict) -> None:
    ids = [row["order_id"] for row in data["orders"]]
    if not ids:
        return
    committed = db.execute(text(queries.COMMITTED_ORDERS), {"ids": ids}).scalars().all()
    if committed:
        more = f" (+{len(committed) - 1} more)" if len(committed) > 1 else ""
        raise BatchRejected(f"order already committed: {committed[0]}{more}")


def _check_outcomes(db: Connection, data: dict) -> None:
    rows = data["outcomes"]
    params = {"ids": [row["order_id"] for row in rows], "delivered": [row["delivered_at"] for row in rows]}
    problem = db.execute(text(queries.OUTCOME_PROBLEMS), params).first()
    if problem is not None:
        order_id, unknown = problem
        raise BatchRejected(
            f"outcome references unknown order: {order_id}"
            if unknown
            else f"delivery precedes approval: {order_id}"
        )


def _insert_dimensions(db: Connection, data: dict) -> None:
    """Insert new reference rows, then reject any whose stored values differ (one query per table)."""
    for table in _DIMENSIONS:
        rows = data[table]
        if not rows:
            continue
        pk, *_ = queries.TABLE_COLUMNS[table]
        columns = queries.TABLE_COLUMNS[table]
        # Sorted so concurrent batches sharing reference rows lock them in the same order.
        ordered = sorted(({name: row[name] for name in columns} for row in rows), key=lambda row: row[pk])
        db.execute(text(queries.INSERT_DIMENSION[table]), ordered)
        stored = {
            row[pk]: row
            for row in db.execute(text(queries.SELECT_DIMENSION[table]), {"ids": [r[pk] for r in rows]})
            .mappings()
            .all()
        }
        for row in rows:
            if any(stored[row[pk]][name] != row[name] for name in columns):
                raise BatchRejected(f"conflicting {table} reference: {row[pk]}")


def _insert_facts(db: Connection, data: dict) -> None:
    for table in _FACTS:
        if data[table]:
            columns = queries.TABLE_COLUMNS[table]
            db.execute(
                text(queries.INSERT_FACT[table]),
                [{name: row[name] for name in columns} for row in data[table]],
            )


def _write(connection: Engine | Connection, batch: Batch, data: dict, sha: str, cutoff) -> dict:
    with _transaction(connection) as db:
        db.execute(text(queries.ADVISORY_LOCK), {"batch_id": batch.batch_id})  # serialise retries
        # Replay first: an accepted batch stays a no-op whatever as_of the caller passes.
        replay = _check_receipt(db, batch, sha)
        if replay is not None:
            return replay
        validate.check_published(batch, cutoff)
        if batch.kind == "orders":
            _check_orders_new(db, data)
        else:
            _check_outcomes(db, data)
        _insert_dimensions(db, data)
        _insert_facts(db, data)
        params = {
            "batch_id": batch.batch_id,
            "sha": sha,
            "kind": batch.kind,
            "available_at": batch.available_at,
        }
        return dict(db.execute(text(queries.INSERT_RECEIPT), params).mappings().one())


def ingest_batch(
    connection: Engine | Connection,
    payload: bytes | str | dict | Batch,
    *,
    as_of: str,
    expected_sha256: str,
) -> dict:
    """Validate and ingest a batch atomically; return its receipt (an exact replay returns the same one).

    Bad data raises `BatchRejected` (a ValueError) after the payload is quarantined. Infrastructure
    errors (lost connection, missing table, ...) propagate unchanged and are never quarantined.
    Pass an Engine or a Connection without an active transaction.
    """
    try:
        raw = validate.parse_payload(payload)
        cutoff = validate.parse_as_of(as_of)
        sha = validate.verify_checksum(raw, expected_sha256)
        batch = validate.parse_batch(raw)
        data = batch.model_dump(mode="python")
        validate.check_keys(data)
        validate.check_complete_orders(batch, data)
        return _write(connection, batch, data, sha, cutoff)
    except _DATA_ERRORS as exc:
        rejection = BatchRejected(_reason(exc))
        try:
            quarantine.store(_engine(connection), payload, rejection.reason)
        except Exception as failure:  # noqa: BLE001 - any quarantine failure only becomes a note
            rejection.add_note(f"quarantine write failed: {type(failure).__name__}")
        raise rejection from None
