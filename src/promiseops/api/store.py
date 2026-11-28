"""Prediction persistence and order lookups (SQLAlchemy Core)."""

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    MetaData,
    Table,
    Text,
    create_engine,
    func,
    literal,
    select,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection, Engine

# Owned by the data ingestion schema (see docs/INTERFACES.md).
ORDERS_TABLE = "orders"
PREDICTIONS_TABLE = "predictions"
SOURCES = ("api", "batch")

metadata = MetaData()

# response_json is TEXT so the stored bytes are returned verbatim (JSONB would normalize them).
predictions = Table(
    PREDICTIONS_TABLE,
    metadata,
    Column("request_id", Text, primary_key=True),
    Column("order_id", Text, nullable=False),
    Column("response_json", Text, nullable=False),
    Column("model_version", Text, nullable=False),
    Column("model_sha256", Text, nullable=False),
    Column("risk_probability", Float(53), nullable=False),
    Column("as_of", DateTime(timezone=True), nullable=False),  # company clock used for this score
    Column("source", Text, nullable=False, server_default="api"),  # 'api' | 'batch'
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# Query-only definition; the table is created by the data ingestion schema, never by us.
_orders_md = MetaData()
orders = Table(
    ORDERS_TABLE,
    _orders_md,
    Column("order_id", Text, primary_key=True),
    Column("approved_at", DateTime(timezone=True), nullable=False),
)


@dataclass(frozen=True)
class StoredPrediction:
    order_id: str
    response_json: str
    model_version: str


def create_db_engine(url: str) -> Engine:
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("postgresql"):
        kwargs.update(pool_size=5, max_overflow=5, pool_timeout=5, connect_args={"connect_timeout": 3})
    elif url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def ensure_schema(engine: Engine) -> None:
    metadata.create_all(engine, checkfirst=True)


def _bind_time(conn: Connection, value: datetime) -> datetime:
    """Aware UTC for postgres; naive UTC for SQLite, which stores DateTime as offset-less text."""
    if value.tzinfo is None:
        raise ValueError("timestamp must be timezone-aware")
    value = value.astimezone(UTC)
    return value.replace(tzinfo=None) if conn.dialect.name == "sqlite" else value


def order_is_released(conn: Connection, order_id: str, as_of: datetime) -> bool:
    stmt = (
        select(literal(1))
        .select_from(orders)
        .where(orders.c.order_id == order_id, orders.c.approved_at <= _bind_time(conn, as_of))
        .limit(1)
    )
    return conn.execute(stmt).first() is not None


def find_prediction(conn: Connection, request_id: str) -> StoredPrediction | None:
    row = conn.execute(
        select(predictions.c.order_id, predictions.c.response_json, predictions.c.model_version).where(
            predictions.c.request_id == request_id
        )
    ).first()
    return None if row is None else StoredPrediction(row.order_id, row.response_json, row.model_version)


def save_prediction(
    conn: Connection,
    *,
    request_id: str,
    order_id: str,
    response_json: str,
    model_version: str,
    model_sha256: str,
    risk_probability: float,
    as_of: datetime,
    source: str = "api",
) -> StoredPrediction:
    """Insert once per request_id and return the stored row, which may be another writer's."""
    if conn.dialect.name == "postgresql":
        insert = postgresql.insert
    elif conn.dialect.name == "sqlite":
        insert = sqlite.insert
    else:
        raise RuntimeError("unsupported database dialect")
    if source not in SOURCES:
        raise ValueError("source must be 'api' or 'batch'")
    stmt = insert(predictions).values(
        request_id=request_id,
        order_id=order_id,
        response_json=response_json,
        model_version=model_version,
        model_sha256=model_sha256,
        risk_probability=risk_probability,
        as_of=_bind_time(conn, as_of),
        source=source,
    )
    conn.execute(stmt.on_conflict_do_nothing(index_elements=["request_id"]))
    stored = find_prediction(conn, request_id)
    if stored is None:
        raise RuntimeError("prediction row missing after insert")
    return stored
