"""Shared builders for the data layer review tests."""

import os
from pathlib import Path

from sqlalchemy import text

from promiseops.contracts import digest

URL = os.environ.get("PROMISEOPS_TEST_DATABASE_URL")
ROOT = Path(__file__).resolve().parents[2]
AS_OF = "2018-02-01T00:00:00+00:00"
TABLES = [
    "customers",
    "sellers",
    "products",
    "orders",
    "items",
    "payments",
    "outcomes",
    "ingestion_receipts",
    "ingestion_quarantine",
]


def counts(eng, tables=TABLES):
    with eng.connect() as c:
        return {t: c.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar_one() for t in tables}


def dims():
    return {
        "customers": [{"customer_id": "c1", "customer_state": "SP"}],
        "sellers": [{"seller_id": "s1", "seller_state": "SP"}, {"seller_id": "s2", "seller_state": "RJ"}],
        "products": [
            {"product_id": "p1", "category": "books", "weight_g": 100},
            {"product_id": "p2", "category": "toys", "weight_g": 250},
        ],
    }


def order_row(oid="o1", cust="c1", approved="2018-01-10T12:00:00+00:00", promised="2018-01-20"):
    return {"order_id": oid, "customer_id": cust, "approved_at": approved, "promised_date": promised}


def item(oid="o1", n=1, prod="p1", seller="s1", price=10, freight=1):
    return {
        "order_id": oid,
        "item_id": n,
        "product_id": prod,
        "seller_id": seller,
        "price": price,
        "freight": freight,
    }


def pay(oid="o1", n=1, typ="credit_card", inst=1, value=11):
    return {"order_id": oid, "sequence": n, "payment_type": typ, "installments": inst, "value": value}


def orders_batch(
    batch_id="b1", available="2018-01-15T00:00:00+00:00", orders=None, items=None, payments=None, **kw
):
    b = {"schema_version": "1.0", "batch_id": batch_id, "kind": "orders", "available_at": available}
    b.update(dims())
    b["orders"] = orders if orders is not None else [order_row()]
    b["items"] = items if items is not None else [item()]
    b["payments"] = payments if payments is not None else [pay()]
    b.update(kw)
    return b


def outcomes_batch(batch_id="ob1", available="2018-01-25T00:00:00+00:00", outcomes=None):
    return {
        "schema_version": "1.0",
        "batch_id": batch_id,
        "kind": "outcomes",
        "available_at": available,
        "outcomes": outcomes
        if outcomes is not None
        else [
            {
                "order_id": "o1",
                "delivered_at": "2018-01-18T12:00:00+00:00",
                "available_at": "2018-01-25T00:00:00+00:00",
            }
        ],
    }


def ingest(eng, payload, as_of=AS_OF, sha=None):
    from promiseops.data import ingest_batch

    return ingest_batch(eng, payload, as_of=as_of, expected_sha256=sha or digest(payload))


def rejected(eng, payload, as_of=AS_OF, sha=None):
    """Run ingest expecting an exception; return the exception."""
    try:
        ingest(eng, payload, as_of, sha)
    except Exception as e:  # noqa
        return e
    return None


def quarantine_rows(eng):
    with eng.connect() as c:
        return c.execute(text("SELECT batch_id, payload, rejection_reason FROM ingestion_quarantine")).all()
