"""Behaviour of the data package fixes: error classification, quarantine content, replay, chunked ids."""

import json

import pandas as pd
import pytest
from data_review_helpers import (
    AS_OF,
    URL,
    counts,
    ingest,
    item,
    order_row,
    orders_batch,
    pay,
    quarantine_rows,
    rejected,
)
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError, ProgrammingError

from promiseops.data import BatchRejected, build_features, ingest_batch

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)


def test_replay_with_earlier_as_of_is_noop_without_quarantine(engine):
    b = orders_batch()
    first = ingest(engine, b)
    before = counts(engine)
    assert ingest(engine, b, as_of="2018-01-01T00:00:00+00:00") == first
    assert counts(engine) == before
    assert counts(engine, ["ingestion_quarantine"]) == {"ingestion_quarantine": 0}


def test_future_batch_never_accepted_is_still_rejected(engine):
    err = rejected(engine, orders_batch(), as_of="2018-01-01T00:00:00+00:00")
    assert isinstance(err, BatchRejected) and "not yet available" in err.reason
    assert counts(engine, ["orders", "ingestion_receipts"]) == {"orders": 0, "ingestion_receipts": 0}
    assert len(quarantine_rows(engine)) == 1


def test_order_already_committed_reason(engine):
    ingest(engine, orders_batch())
    err = rejected(engine, orders_batch(batch_id="b2", items=[item(n=1), item(n=2, prod="p2")]))
    assert isinstance(err, BatchRejected)
    assert "already committed" in err.reason and "o1" in err.reason
    assert "already committed" in quarantine_rows(engine)[-1].rejection_reason


def test_quarantine_reason_has_no_sql_or_values(engine):
    err = rejected(engine, orders_batch(items=[item(prod="pX-secret")]))
    assert isinstance(err, BatchRejected) and isinstance(err, ValueError)
    for text_ in (str(err), quarantine_rows(engine)[0].rejection_reason, repr(err.__cause__)):
        assert "[SQL" not in text_ and "parameters" not in text_ and "INSERT" not in text_
        assert "pX-secret" not in text_
    reason = quarantine_rows(engine)[0].rejection_reason
    assert "\n" not in reason and "ForeignKeyViolation" in reason and "items_product_id_fkey" in reason


def test_schema_error_reason_names_locations_not_values(engine):
    b = orders_batch(items=[item(price=-123456)])
    err = rejected(engine, b)
    assert isinstance(err, BatchRejected)
    assert "items.0.price" in err.reason and "123456" not in err.reason


def test_operational_error_propagates_without_quarantine(engine):
    bad = create_engine("postgresql+psycopg://nobody:x@127.0.0.1:1/none")
    b = orders_batch()
    with pytest.raises(OperationalError):
        ingest_batch(bad, b, as_of=AS_OF, expected_sha256=json_digest(b))
    assert counts(engine, ["ingestion_quarantine"]) == {"ingestion_quarantine": 0}


def test_missing_table_propagates_unchanged_and_is_not_quarantined(engine):
    with engine.begin() as c:
        c.execute(text("DROP TABLE ingestion_receipts CASCADE"))
    with pytest.raises(ProgrammingError):
        ingest(engine, orders_batch())
    assert counts(engine, ["ingestion_quarantine"]) == {"ingestion_quarantine": 0}


def test_data_error_is_quarantined_as_data_problem(engine):
    b = orders_batch(
        orders=[order_row("o1"), order_row("o2")],
        items=[item("o1"), item("o2", n=3_000_000_000)],
        payments=[pay("o1"), pay("o2")],
    )
    err = rejected(engine, b)
    assert isinstance(err, BatchRejected) and "DataError" in err.reason
    rows = quarantine_rows(engine)
    assert len(rows) == 1 and "[SQL" not in rows[0].rejection_reason
    assert counts(engine, ["items", "orders", "ingestion_receipts"]) == {
        "items": 0,
        "orders": 0,
        "ingestion_receipts": 0,
    }


def test_quarantine_failure_keeps_original_rejection_with_note(engine):
    with engine.begin() as c:
        c.execute(text("DROP TABLE ingestion_quarantine"))
    err = rejected(engine, orders_batch(), sha="0" * 64)
    assert isinstance(err, BatchRejected) and "SHA256 mismatch" in err.reason
    notes = " ".join(getattr(err, "__notes__", []))
    assert "quarantine write failed" in notes and "SQL" not in notes


def test_quarantine_keeps_original_text_and_non_finite_payloads(engine):
    b = orders_batch(items=[item(prod="pX")])
    text_payload = json.dumps(b, indent=3)
    rejected_text = rejected(engine, text_payload)
    assert isinstance(rejected_text, BatchRejected)
    assert quarantine_rows(engine)[0].payload == b

    with pytest.raises(BatchRejected):
        ingest_batch(engine, "not json{", as_of=AS_OF, expected_sha256="0" * 64)
    assert quarantine_rows(engine)[1].payload == "not json{"

    nan_batch = orders_batch(batch_id="bn", items=[item(price=float("nan"))])
    assert rejected(engine, nan_batch, sha="0" * 64) is not None
    assert quarantine_rows(engine)[2].payload["items"][0]["price"] == "NaN"


def test_build_features_70000_ids_equals_concatenated_smaller_calls(engine):
    orders = [order_row(f"o{i}") for i in range(1, 6)]
    ingest(
        engine,
        orders_batch(
            orders=orders,
            items=[item(o["order_id"]) for o in orders],
            payments=[pay(o["order_id"]) for o in orders],
        ),
    )
    ids = [f"x{i}" for i in range(70_000)]
    for position, order_id in zip((0, 15_000, 30_000, 45_000, 69_999), ("o4", "o1", "o5", "o2", "o3")):
        ids[position] = order_id
    big = build_features(engine, ids, as_of=AS_OF)
    parts = [build_features(engine, ids[i : i + 10_000], as_of=AS_OF) for i in range(0, len(ids), 10_000)]
    small = pd.concat([part for part in parts if not part.empty], ignore_index=True)
    pd.testing.assert_frame_equal(big, small)
    assert list(big.order_id) == ["o4", "o1", "o5", "o2", "o3"]


def test_build_features_many_real_orders_keep_first_occurrence_order(engine, monkeypatch):
    from promiseops.data import features

    monkeypatch.setattr(features, "ID_CHUNK", 2)
    orders = [order_row(f"o{i}") for i in range(1, 6)]
    ingest(
        engine,
        orders_batch(
            orders=orders,
            items=[item(o["order_id"]) for o in orders],
            payments=[pay(o["order_id"]) for o in orders],
        ),
    )
    ids = ["o5", "o2", "nope", "o2", "o4", "o1", "o3"]
    assert list(build_features(engine, ids, as_of=AS_OF).order_id) == ["o5", "o2", "o4", "o1", "o3"]


def json_digest(payload):
    from promiseops.contracts import digest

    return digest(payload)
