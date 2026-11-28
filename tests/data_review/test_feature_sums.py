"""Feature sums are exact and do not depend on the order PostgreSQL adds rows in (parallel plans)."""

from decimal import Decimal

import pytest
from data_review_helpers import URL
from sqlalchemy import text

from promiseops.data import build_features

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)

AS_OF = "2018-12-01T00:00:00+00:00"
ORDERS, ITEMS_PER_ORDER = 3_000, 7
FORCE_PARALLEL = (
    "SET parallel_setup_cost = 0",
    "SET parallel_tuple_cost = 0",
    "SET min_parallel_table_scan_size = 0",
    "SET max_parallel_workers_per_gather = 4",
)


def _seed(engine):
    """Orders whose item prices (x.y1 cents) make float addition order-dependent."""
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO customers VALUES ('c1', 'SP')"))
        conn.execute(text("INSERT INTO sellers VALUES ('s1', 'SP'), ('s2', 'RJ')"))
        conn.execute(text("INSERT INTO products VALUES ('p1', 'cat', 0.1), ('p2', 'cat', 1234.7)"))
        conn.execute(
            text(
                "INSERT INTO orders SELECT 'o' || g, 'c1', timestamptz '2018-01-10 12:00+00', date '2018-02-01'"
                " FROM generate_series(1, :n) g"
            ),
            {"n": ORDERS},
        )
        conn.execute(
            text(
                "INSERT INTO items SELECT 'o' || g, k, CASE WHEN k % 2 = 0 THEN 'p1' ELSE 'p2' END,"
                " CASE WHEN k % 3 = 0 THEN 's2' ELSE 's1' END,"
                " ((g * 37 + k * 101) % 100000) / 100.0 + 0.01, ((g + k) % 997) / 10.0 + 0.1"
                " FROM generate_series(1, :n) g, generate_series(1, :k) k"
            ),
            {"n": ORDERS, "k": ITEMS_PER_ORDER},
        )
        conn.execute(
            text(
                "INSERT INTO payments SELECT 'o' || g, s, 'credit_card', 1, ((g * 13 + s * 7) % 50000) / 100.0 + 0.3"
                " FROM generate_series(1, :n) g, generate_series(1, 3) s"
            ),
            {"n": ORDERS},
        )
    return [f"o{g}" for g in range(1, ORDERS + 1)]


def test_sums_equal_exact_decimal_sums(engine):
    ids = _seed(engine)
    frame = build_features(engine, ids, as_of=AS_OF).set_index("order_id")
    with engine.connect() as conn:
        prices = conn.execute(text("SELECT order_id, price::text, freight::text FROM items")).all()
        values = conn.execute(text("SELECT order_id, value::text FROM payments")).all()
    price, freight, payment = {}, {}, {}
    for order_id, p, f in prices:
        price[order_id] = price.get(order_id, Decimal(0)) + Decimal(p)
        freight[order_id] = freight.get(order_id, Decimal(0)) + Decimal(f)
    for order_id, v in values:
        payment[order_id] = payment.get(order_id, Decimal(0)) + Decimal(v)
    assert all(frame.at[o, "total_price"] == float(price[o]) for o in ids)
    assert all(frame.at[o, "total_freight"] == float(freight[o]) for o in ids)
    assert all(frame.at[o, "payment_total"] == float(payment[o]) for o in ids)


def test_parallel_plans_give_identical_features(engine):
    ids = _seed(engine)
    with engine.connect() as conn:
        conn.execute(text("ANALYZE"))
        for statement in FORCE_PARALLEL:
            conn.execute(text(statement))
        runs = [build_features(conn, ids, as_of=AS_OF) for _ in range(5)]
    serial = build_features(engine, ids, as_of=AS_OF)
    for frame in runs:
        assert frame.equals(serial)
