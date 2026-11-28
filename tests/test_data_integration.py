"""PromiseOps ingestion smoke/integration test; requires a disposable PostgreSQL DB.

Run with PROMISEOPS_TEST_DATABASE_URL set. This test creates its own schema,
so it does not touch the project's production tables.
"""

import os
import uuid
from pathlib import Path

import pytest
from sqlalchemy import create_engine, event, text

from promiseops.contracts import digest
from promiseops.data import build_features, ingest_batch

URL = os.getenv("PROMISEOPS_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL integration tests"
)


@pytest.fixture
def isolated_db():
    engine = create_engine(URL)
    schema = "test_promiseops_" + uuid.uuid4().hex[:12]
    with engine.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))

    # Set search_path on every checked-out connection; isolated test schema.
    @event.listens_for(engine, "checkout")
    def search_path(dbapi_conn, record, proxy):
        cursor = dbapi_conn.cursor()
        cursor.execute(f'SET search_path TO "{schema}"')
        cursor.close()

    try:
        sql_path = Path(__file__).resolve().parents[1] / "sql" / "001_initial_schema.sql"
        ddl = sql_path.read_text(encoding="utf-8")
        ddl = ddl.replace("BEGIN;", "").replace("COMMIT;", "")
        with engine.begin() as conn:
            for statement in ddl.split(";"):
                if statement.strip():
                    conn.exec_driver_sql(statement)
        yield engine
    finally:
        event.remove(engine, "checkout", search_path)
        with engine.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        engine.dispose()


def test_ingestion_replay_features_and_quarantine(isolated_db):
    engine = isolated_db
    now = "2018-01-20T00:00:00+00:00"
    order = {
        "schema_version": "1.0",
        "batch_id": "smoke_orders_1",
        "kind": "orders",
        "available_at": "2018-01-10T00:00:00+00:00",
        "customers": [{"customer_id": "c1", "customer_state": "SP"}],
        "sellers": [{"seller_id": "s1", "seller_state": "RJ"}],
        "products": [{"product_id": "p1", "category": "books", "weight_g": 100}],
        "orders": [
            {
                "order_id": "o1",
                "customer_id": "c1",
                "approved_at": "2018-01-01T12:00:00+00:00",
                "promised_date": "2018-01-05",
            }
        ],
        "items": [
            {
                "order_id": "o1",
                "item_id": 1,
                "product_id": "p1",
                "seller_id": "s1",
                "price": 10,
                "freight": 2,
            },
            {
                "order_id": "o1",
                "item_id": 2,
                "product_id": "p1",
                "seller_id": "s1",
                "price": 20,
                "freight": 3,
            },
        ],
        "payments": [
            {"order_id": "o1", "sequence": 1, "payment_type": "credit_card", "installments": 2, "value": 15},
            {"order_id": "o1", "sequence": 2, "payment_type": "voucher", "installments": 0, "value": 20},
        ],
    }
    first = ingest_batch(engine, order, as_of=now, expected_sha256=digest(order))
    second = ingest_batch(engine, order, as_of=now, expected_sha256=digest(order))
    assert first["batch_id"] == second["batch_id"]
    frame = build_features(engine, ["o1"], as_of=now)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["item_count"] == 2
    assert row["total_price"] == 30
    assert row["payment_total"] == 35  # not 70: no join fanout
    assert row["total_weight_g"] == 200
    assert row["interstate_fraction"] == 1
    assert "late_label" not in frame.columns

    outcome = {
        "schema_version": "1.0",
        "batch_id": "smoke_outcomes_1",
        "kind": "outcomes",
        "available_at": "2018-01-15T00:00:00+00:00",
        "outcomes": [
            {
                "order_id": "o1",
                "delivered_at": "2018-01-08T12:00:00+00:00",
                "available_at": "2018-01-15T00:00:00+00:00",
            }
        ],
    }
    ingest_batch(engine, outcome, as_of=now, expected_sha256=digest(outcome))
    assert build_features(engine, ["o1"], as_of="2018-01-14T00:00:00Z", labeled=True).empty
    labeled = build_features(engine, ["o1"], as_of=now, labeled=True)
    assert len(labeled) == 1
    assert int(labeled.iloc[0]["late_label"]) == 1
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        ingest_batch(engine, order, as_of=now, expected_sha256="0" * 64)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM ingestion_receipts")).scalar_one() == 2
        assert conn.execute(text("SELECT COUNT(*) FROM ingestion_quarantine")).scalar_one() >= 1
