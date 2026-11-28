import json

import pandas as pd
import pytest
from data_review_helpers import (
    AS_OF,
    ROOT,
    URL,
    ingest,
    item,
    order_row,
    orders_batch,
    outcomes_batch,
    pay,
)
from sqlalchemy import text

from promiseops.data import FEATURE_COLUMNS, build_features

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)


def multi_batch(batch_id="m1", **kw):
    return orders_batch(
        batch_id=batch_id,
        orders=[order_row("o1", promised="2018-01-20")],
        items=[
            item("o1", 1, "p1", "s1", 10, 1),
            item("o1", 2, "p2", "s2", 30, 2),
            item("o1", 3, "p2", "s2", 20, 3),
        ],
        payments=[pay("o1", 1, "voucher", 1, 5), pay("o1", 2, "credit_card", 6, 50)],
        **kw,
    )


def test_16_join_inflation(engine):
    ingest(engine, multi_batch())
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert f.item_count == 3 and f.seller_count == 2
    assert f.total_price == 60 and f.total_freight == 6
    assert f.total_weight_g == 100 + 250 + 250
    assert f.payment_total == 55
    assert f.max_installments == 6


def test_17a_primary_by_price(engine):
    ingest(engine, multi_batch())
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert f.primary_seller_state == "RJ" and f.primary_category == "toys"
    assert f.primary_payment_type == "credit_card"


def test_17b_ties(engine):
    b = orders_batch(
        items=[item("o1", 2, "p2", "s2", 10), item("o1", 1, "p1", "s1", 10)],
        payments=[pay("o1", 2, "boleto", 1, 5), pay("o1", 1, "voucher", 1, 5)],
    )
    ingest(engine, b)
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert f.primary_seller_state == "SP" and f.primary_category == "books"  # item 1
    assert f.primary_payment_type == "voucher"  # sequence 1


def test_18_interstate_fraction(engine):
    ingest(engine, multi_batch())  # customer SP; sellers s1 SP, s2 RJ -> 2 of 3 items
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert f.interstate_fraction == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "approved,promised,hour,wd,pdays",
    [
        ("2018-01-11T01:30:00+00:00", "2018-01-20", 23, 2, 10),  # local 2018-01-10 23:30 Wed
        ("2018-01-11T02:59:00+00:00", "2018-01-11", 23, 2, 1),
        ("2017-11-15T12:00:00+00:00", "2017-11-20", 10, 2, 5),  # DST UTC-2: 10:00 local, Wed
        ("2017-11-15T01:30:00+00:00", "2017-11-20", 23, 1, 6),  # local 11-14 23:30 Tue
        ("2018-01-14T02:00:00+00:00", "2018-01-20", 23, 6, 7),  # local Sat 13th 23:00? -> see below
    ],
)
def test_19_local_time(engine, approved, promised, hour, wd, pdays):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    loc = datetime.fromisoformat(approved).astimezone(ZoneInfo("America/Sao_Paulo"))
    exp_h, exp_wd = loc.hour, loc.weekday()
    exp_p = (datetime.fromisoformat(promised).date() - loc.date()).days
    ingest(
        engine,
        orders_batch(
            available="2018-02-01T00:00:00+00:00", orders=[order_row(approved=approved, promised=promised)]
        ),
        as_of="2018-03-01T00:00:00+00:00",
    )
    f = build_features(engine, ["o1"], as_of="2018-03-01T00:00:00+00:00").iloc[0]
    assert (f.approval_hour, f.approval_weekday, f.promise_days) == (exp_h, exp_wd, exp_p)


def test_19b_explicit_values(engine):
    ingest(
        engine, orders_batch(orders=[order_row(approved="2018-01-11T01:30:00+00:00", promised="2018-01-20")])
    )
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert (f.approval_hour, f.approval_weekday, f.promise_days) == (23, 2, 10)


def test_19c_dst_explicit(engine):
    ingest(
        engine,
        orders_batch(
            orders=[order_row(approved="2017-11-15T12:00:00+00:00", promised="2017-11-20")],
            available="2017-11-16T00:00:00+00:00",
        ),
        as_of="2017-12-01T00:00:00+00:00",
    )
    f = build_features(engine, ["o1"], as_of="2017-12-01T00:00:00+00:00").iloc[0]
    assert f.approval_hour == 10 and f.approval_weekday == 2


def test_20a_as_of_leakage(engine):
    b = orders_batch(
        orders=[
            order_row("o1", approved="2018-01-10T00:00:00+00:00"),
            order_row("o2", approved="2018-01-12T00:00:00+00:00"),
        ],
        items=[item("o1"), item("o2")],
        payments=[pay("o1"), pay("o2")],
    )
    ingest(engine, b)
    f = build_features(engine, ["o1", "o2"], as_of="2018-01-11T00:00:00+00:00")
    assert list(f.order_id) == ["o1"]
    f = build_features(engine, ["o1", "o2"], as_of="2018-01-12T00:00:00+00:00")
    assert list(f.order_id) == ["o1", "o2"]  # boundary inclusive


def test_20b_unlabeled_no_outcome_fields(engine):
    ingest(engine, orders_batch())
    ingest(engine, outcomes_batch())
    f = build_features(engine, ["o1"], as_of=AS_OF)
    assert list(f.columns) == ["order_id", *FEATURE_COLUMNS]
    assert "late_label" not in f.columns


def test_20c_labeled_respects_available_at(engine):
    ingest(engine, orders_batch())
    ingest(engine, outcomes_batch())  # available 2018-01-25
    assert build_features(engine, ["o1"], as_of="2018-01-24T23:59:59+00:00", labeled=True).empty
    f = build_features(engine, ["o1"], as_of="2018-01-25T00:00:00+00:00", labeled=True)
    assert len(f) == 1 and "late_label" in f.columns
    assert list(f.columns) == ["order_id", *FEATURE_COLUMNS, "late_label"]


def test_20d_empty_labeled_columns(engine):
    f = build_features(engine, [], as_of=AS_OF, labeled=True)
    assert list(f.columns) == ["order_id", *FEATURE_COLUMNS, "late_label"]
    f = build_features(engine, ["zz"], as_of=AS_OF, labeled=True)
    assert list(f.columns) == ["order_id", *FEATURE_COLUMNS, "late_label"]


@pytest.mark.parametrize(
    "delivered",
    [
        "2018-01-21T01:59:59+00:00",  # Jan 2018 is Brazil DST (UTC-2): local 2018-01-20 23:59:59 -> not late
        "2018-01-21T02:00:00+00:00",  # local 2018-01-21 00:00 -> late
        "2018-01-21T02:30:00+00:00",  # task spec assumed UTC-3; DST makes this late
        "2018-01-21T03:30:00+00:00",
        "2018-01-20T23:59:00+00:00",
        "2018-01-20T00:00:00+00:00",
    ],
)
def test_21_late_label(engine, delivered):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    late = int(
        datetime.fromisoformat(delivered).astimezone(ZoneInfo("America/Sao_Paulo")).date().isoformat()
        > "2018-01-20"
    )
    ingest(engine, orders_batch(orders=[order_row("o1", promised="2018-01-20")]))
    ingest(
        engine,
        outcomes_batch(
            outcomes=[
                {"order_id": "o1", "delivered_at": delivered, "available_at": "2018-01-28T00:00:00+00:00"}
            ],
            available="2018-01-28T00:00:00+00:00",
        ),
    )
    f = build_features(engine, ["o1"], as_of=AS_OF, labeled=True)
    assert int(f.iloc[0].late_label) == late


def test_21b_late_label_standard_time_utc_minus3(engine):
    # June 2018: no DST, UTC-3. promised 2018-06-20. 02:30Z = 23:30 local 06-20 -> not late; 03:30Z -> late
    for i, (d, late) in enumerate([("2018-06-21T02:30:00+00:00", 0), ("2018-06-21T03:30:00+00:00", 1)]):
        oid = f"w{i}"
        ingest(
            engine,
            orders_batch(
                batch_id=f"ob{i}",
                available="2018-06-11T00:00:00+00:00",
                orders=[order_row(oid, approved="2018-06-10T12:00:00+00:00", promised="2018-06-20")],
                items=[item(oid)],
                payments=[pay(oid)],
            ),
            as_of="2018-08-01T00:00:00+00:00",
        )
        ingest(
            engine,
            outcomes_batch(
                batch_id=f"oc{i}",
                available="2018-06-28T00:00:00+00:00",
                outcomes=[{"order_id": oid, "delivered_at": d, "available_at": "2018-06-28T00:00:00+00:00"}],
            ),
            as_of="2018-08-01T00:00:00+00:00",
        )
        f = build_features(engine, [oid], as_of="2018-08-01T00:00:00+00:00", labeled=True)
        assert int(f.iloc[0].late_label) == late


def test_22_dtypes(engine):
    ingest(engine, multi_batch())
    f = build_features(engine, ["o1"], as_of=AS_OF)
    for c in [
        "item_count",
        "seller_count",
        "max_installments",
        "promise_days",
        "approval_hour",
        "approval_weekday",
    ]:
        assert pd.api.types.is_integer_dtype(f[c]), c
    for c in ["total_price", "total_freight", "total_weight_g", "payment_total", "interstate_fraction"]:
        assert pd.api.types.is_float_dtype(f[c]), c
    assert f.customer_state.iloc[0] == "SP"  # char(2) padding irrelevant for 2 letters


def test_23_order_and_dupes(engine):
    b = orders_batch(
        orders=[order_row(x) for x in ("o1", "o2", "o3")],
        items=[item(x) for x in ("o1", "o2", "o3")],
        payments=[pay(x) for x in ("o1", "o2", "o3")],
    )
    ingest(engine, b)
    f = build_features(engine, ["o3", "zz", "o1", "o3", "o2", "o1"], as_of=AS_OF)
    assert list(f.order_id) == ["o3", "o1", "o2"]


def test_23b_labeled_order_preserved(engine):
    b = orders_batch(
        orders=[order_row(x) for x in ("o1", "o2")],
        items=[item(x) for x in ("o1", "o2")],
        payments=[pay(x) for x in ("o1", "o2")],
    )
    ingest(engine, b)
    ingest(
        engine,
        outcomes_batch(
            outcomes=[
                {
                    "order_id": x,
                    "delivered_at": "2018-01-18T12:00:00+00:00",
                    "available_at": "2018-01-25T00:00:00+00:00",
                }
                for x in ("o1", "o2")
            ]
        ),
    )
    assert list(build_features(engine, ["o2", "o1"], as_of=AS_OF, labeled=True).order_id) == ["o2", "o1"]


def test_24_param_limit(engine):
    ingest(engine, orders_batch())
    ids = ["o1"] + [f"x{i}" for i in range(13999)]
    f = build_features(engine, ids, as_of=AS_OF)
    assert list(f.order_id) == ["o1"]


def test_24b_param_limit_just_under(engine):
    ingest(engine, orders_batch())
    ids = ["o1"] + [f"x{i}" for i in range(13000)]  # 5*13001 = 65005 < 65535
    assert list(build_features(engine, ids, as_of=AS_OF).order_id) == ["o1"]


def test_25_engine_and_connection(engine):
    ingest(engine, orders_batch())
    with engine.begin() as conn:
        f = build_features(conn, ["o1"], as_of=AS_OF)
        assert len(f) == 1
        assert conn.in_transaction()
    with engine.connect() as conn:
        assert len(build_features(conn, ["o1"], as_of=AS_OF)) == 1


def test_25b_connection_sees_uncommitted_in_same_tx(engine):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO customers VALUES ('c1','SP')"))
        assert build_features(conn, ["o1"], as_of=AS_OF).empty


def test_26_columns_match_contract(engine):
    expected = json.loads((ROOT / "contracts/features.json").read_text())
    assert FEATURE_COLUMNS == expected
    ingest(engine, orders_batch())
    f = build_features(engine, ["o1"], as_of=AS_OF)
    assert list(f.columns) == ["order_id", *expected]


def test_x1_publication_lag_documented_rule(engine):
    # S1 rule: an order is available once approved_at <= as_of (predict at approval);
    # the batch available_at (01-15) only orders ingestion and replay, it does not hide the order.
    ingest(engine, orders_batch())
    assert list(build_features(engine, ["o1"], as_of="2018-01-12T00:00:00+00:00").order_id) == ["o1"]
    assert build_features(engine, ["o1"], as_of="2018-01-10T11:59:59+00:00").empty


def test_x2_order_with_zero_price_and_weight_nulls(engine):
    b = orders_batch(items=[item(price=0, freight=0)], payments=[pay(value=0, inst=0)])
    ingest(engine, b)
    f = build_features(engine, ["o1"], as_of=AS_OF).iloc[0]
    assert f.total_price == 0 and f.payment_total == 0 and f.max_installments == 0


def test_x3_labeled_unlabeled_same_features(engine):
    ingest(engine, multi_batch())
    ingest(engine, outcomes_batch())
    a = build_features(engine, ["o1"], as_of=AS_OF)
    b = build_features(engine, ["o1"], as_of=AS_OF, labeled=True).drop(columns="late_label")
    pd.testing.assert_frame_equal(a, b)


def test_x4_non_list_iterables(engine):
    ingest(engine, orders_batch())
    assert len(build_features(engine, iter(["o1"]), as_of=AS_OF)) == 1
    assert len(build_features(engine, ("o1",), as_of=AS_OF)) == 1


@pytest.mark.parametrize(
    "n",
    [65533, 65534, 96000],
)
def test_24c_param_limit_large(engine, n):
    # Real driver limit (psycopg3 reuses named params; ids not bound 5x): ids + cutoff + labeled <= 65535
    ingest(engine, orders_batch())
    ids = ["o1"] + [f"x{i}" for i in range(n - 1)]
    f = build_features(engine, ids, as_of=AS_OF)
    assert list(f.order_id) == ["o1"]
