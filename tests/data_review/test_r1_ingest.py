import copy
import json
import threading

import pytest
from data_review_helpers import (
    AS_OF,
    URL,
    counts,
    dims,
    ingest,
    item,
    order_row,
    orders_batch,
    outcomes_batch,
    pay,
    quarantine_rows,
    rejected,
)
from sqlalchemy import create_engine, text

from promiseops.contracts import digest
from promiseops.data import ingest_batch

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)


SRC = ["customers", "sellers", "products", "orders", "items", "payments", "outcomes", "ingestion_receipts"]


def assert_rejected_clean(eng, payload, as_of=AS_OF, sha=None, before=None):
    before = before or counts(eng, SRC)
    err = rejected(eng, payload, as_of, sha)
    assert err is not None, "batch was accepted"
    assert counts(eng, SRC) == before, "rows leaked from rejected batch"
    q = quarantine_rows(eng)
    assert q and q[-1].rejection_reason
    return err


def test_01_exact_replay_noop(engine):
    b = orders_batch()
    r1 = ingest(engine, b)
    c1 = counts(engine)
    r2 = ingest(engine, copy.deepcopy(b))
    assert counts(engine) == c1
    assert r1 == r2


def test_02_same_id_different_payload(engine):
    ingest(engine, orders_batch())
    c1 = counts(engine, SRC)
    b2 = orders_batch(orders=[order_row("o2")], items=[item("o2")], payments=[pay("o2")])
    err = rejected(engine, b2)
    assert err is not None
    assert counts(engine, SRC) == c1
    q = quarantine_rows(engine)
    assert len(q) == 1 and "different content" in q[0].rejection_reason


def test_03_checksum_mismatch(engine):
    b = orders_batch()
    assert_rejected_clean(engine, b, sha="0" * 64)
    assert counts(engine, ["ingestion_receipts", "orders"]) == {"ingestion_receipts": 0, "orders": 0}


def test_03b_checksum_uppercase_or_garbage(engine):
    b = orders_batch()
    assert_rejected_clean(engine, b, sha=digest(b).upper())


def test_04a_missing_product_fk(engine):
    b = orders_batch(items=[item(prod="pX")])
    assert_rejected_clean(engine, b)
    assert counts(engine, ["customers", "sellers", "products", "orders"]) == {
        "customers": 0,
        "sellers": 0,
        "products": 0,
        "orders": 0,
    }


def test_04b_missing_customer_fk(engine):
    b = orders_batch(orders=[order_row(cust="cX")])
    assert_rejected_clean(engine, b)


def test_04c_missing_seller_fk(engine):
    b = orders_batch(items=[item(seller="sX")])
    assert_rejected_clean(engine, b)


def test_05_duplicate_key_in_batch(engine):
    b = orders_batch(items=[item(n=1), item(n=1, price=5)])
    assert_rejected_clean(engine, b)
    b = orders_batch(batch_id="b2", payments=[pay(n=1), pay(n=1)])
    assert_rejected_clean(engine, b)
    d = dims()
    d["customers"] = d["customers"] * 2
    b = orders_batch(batch_id="b3", **d)
    assert_rejected_clean(
        engine, b
    )  # identical duplicated dimension rows in one batch: contract says duplicate keys rejected


def test_06_future_publication(engine):
    b = orders_batch(available="2018-03-01T00:00:00+00:00")
    assert_rejected_clean(engine, b)


def test_07_changed_immutable_dimension(engine):
    ingest(engine, orders_batch())
    d = dims()
    d["customers"] = [{"customer_id": "c1", "customer_state": "RJ"}]
    b = orders_batch(batch_id="b2", orders=[order_row("o2")], items=[item("o2")], payments=[pay("o2")], **d)
    assert_rejected_clean(engine, b)
    with engine.connect() as c:
        assert c.execute(text("SELECT customer_state FROM customers")).scalar_one().strip() == "SP"


def test_07b_changed_product_and_seller(engine):
    ingest(engine, orders_batch())
    d = dims()
    d["products"][0]["weight_g"] = 999
    b = orders_batch(batch_id="b2", orders=[order_row("o2")], items=[item("o2")], payments=[pay("o2")], **d)
    assert_rejected_clean(engine, b)


def test_07c_identical_dimension_reuse_ok(engine):
    ingest(engine, orders_batch())
    b = orders_batch(batch_id="b2", orders=[order_row("o2")], items=[item("o2")], payments=[pay("o2")])
    ingest(engine, b)
    assert counts(engine, ["customers", "orders"]) == {"customers": 1, "orders": 2}


def test_08a_add_item_to_committed_order(engine):
    ingest(engine, orders_batch())
    b = orders_batch(batch_id="b2", items=[item(n=1), item(n=2, prod="p2")])
    assert_rejected_clean(engine, b)


def test_08b_extra_payment_only_batch(engine):
    ingest(engine, orders_batch())
    # orders batch referencing an already committed order with only a new payment
    b = orders_batch(
        batch_id="b2", orders=[order_row("o2")], items=[item("o2")], payments=[pay("o2"), pay("o1", n=2)]
    )
    assert_rejected_clean(engine, b)


def test_09a_outcome_unknown_order(engine):
    ingest(engine, orders_batch())
    b = outcomes_batch(
        outcomes=[
            {
                "order_id": "nope",
                "delivered_at": "2018-01-18T12:00:00+00:00",
                "available_at": "2018-01-25T00:00:00+00:00",
            }
        ]
    )
    assert_rejected_clean(engine, b)


def test_09b_delivered_before_approved(engine):
    ingest(engine, orders_batch())
    b = outcomes_batch(
        outcomes=[
            {
                "order_id": "o1",
                "delivered_at": "2018-01-09T12:00:00+00:00",
                "available_at": "2018-01-25T00:00:00+00:00",
            }
        ]
    )
    assert_rejected_clean(engine, b)


def test_09c_batch_available_before_outcome_available(engine):
    ingest(engine, orders_batch())
    b = outcomes_batch(available="2018-01-20T00:00:00+00:00")
    assert_rejected_clean(engine, b)


def test_09d_outcome_available_before_delivery(engine):
    ingest(engine, orders_batch())
    b = outcomes_batch(
        outcomes=[
            {
                "order_id": "o1",
                "delivered_at": "2018-01-18T12:00:00+00:00",
                "available_at": "2018-01-17T00:00:00+00:00",
            }
        ]
    )
    assert_rejected_clean(engine, b)


def test_09e_duplicate_outcome_for_order_new_batch(engine):
    ingest(engine, orders_batch())
    ingest(engine, outcomes_batch())
    b = outcomes_batch(
        batch_id="ob2",
        outcomes=[
            {
                "order_id": "o1",
                "delivered_at": "2018-01-19T12:00:00+00:00",
                "available_at": "2018-01-25T00:00:00+00:00",
            }
        ],
    )
    assert_rejected_clean(engine, b)


def test_09f_outcome_batch_published_before_order_approval_known(engine):
    # Outcome batch published (and available) before the order's own batch was published: facts ok per row.
    # Contract: "Batch publication cannot precede the facts it contains" -> delivered_at 2018-01-18 > batch available 2018-01-17 impossible via available>=delivered.
    ingest(engine, orders_batch())
    b = outcomes_batch(
        available="2018-01-17T00:00:00+00:00",
        outcomes=[
            {
                "order_id": "o1",
                "delivered_at": "2018-01-16T00:00:00+00:00",
                "available_at": "2018-01-17T00:00:00+00:00",
            }
        ],
    )
    ingest(engine, b)  # valid


def test_10a_unknown_field_top_level(engine):
    b = orders_batch(bogus=1)
    assert_rejected_clean(engine, b)


def test_10b_unknown_field_row(engine):
    b = orders_batch(items=[dict(item(), extra="x")])
    assert_rejected_clean(engine, b)


def test_10c_bad_schema_version(engine):
    b = orders_batch(schema_version="2.0")
    assert_rejected_clean(engine, b)


def test_11a_nan(engine):
    b = orders_batch(items=[item(price=float("nan"))])
    err = rejected(engine, b, sha="0" * 64)  # digest(b) itself raises on NaN
    assert err is not None
    assert counts(engine, SRC) == {t: 0 for t in SRC}
    assert quarantine_rows(engine), "NaN payload not quarantined"


def test_11b_infinity(engine):
    b = orders_batch(items=[item(price=float("inf"))])
    assert rejected(engine, b, sha="0" * 64) is not None
    assert counts(engine, SRC) == {t: 0 for t in SRC}
    assert quarantine_rows(engine)


def test_11c_negative(engine):
    for b in (
        orders_batch(items=[item(price=-1)]),
        orders_batch(batch_id="b2", items=[item(freight=-1)]),
        orders_batch(batch_id="b3", payments=[pay(value=-5)]),
    ):
        assert_rejected_clean(engine, b)


def test_12_atomicity_late_failure(engine):
    # Last order's payment/item references missing FK -> first order and dims must roll back.
    b = orders_batch(
        orders=[order_row("o1"), order_row("o2")],
        items=[item("o1"), item("o2", prod="pZ")],
        payments=[pay("o1"), pay("o2")],
    )
    assert_rejected_clean(engine, b)


def test_12b_atomicity_db_check_not_in_pydantic(engine):
    # category length 100 vs varchar; weight float; installments... try state char(2) padding / varchar overflow:
    # payment_type max_length 40 equal in both. Use item_id int overflow (> int32) not bounded by pydantic.
    b = orders_batch(
        orders=[order_row("o1"), order_row("o2")],
        items=[item("o1"), item("o2", n=3_000_000_000)],
        payments=[pay("o1"), pay("o2")],
    )
    assert_rejected_clean(engine, b)


def test_13a_quarantine_content(engine):
    b = orders_batch(items=[item(prod="pX")])
    rejected(engine, b)
    q = quarantine_rows(engine)
    assert len(q) == 1
    assert q[0].batch_id == "b1"
    assert q[0].payload == json.loads(json.dumps(b))
    assert q[0].rejection_reason


def test_13b_infra_outage_behaviour(engine):
    bad = create_engine("postgresql+psycopg://nobody:x@127.0.0.1:1/none")
    b = orders_batch()
    try:
        ingest_batch(bad, b, as_of=AS_OF, expected_sha256=digest(b))
    except Exception as e:  # noqa: BLE001
        name, msg = type(e).__name__, str(e)[:300]
    else:
        pytest.fail("no exception")
    # An infra outage should surface as an OperationalError, not as a generic RuntimeError that mentions quarantine.
    assert name == "OperationalError", f"infra error surfaced as {name}: {msg}"


def test_13c_infra_error_after_connect_is_quarantined_as_rejection(engine):
    # closed/disposed engine pointed at a DB that dies mid-way: simulate by dropping a required table.
    with engine.begin() as c:
        c.execute(text("DROP TABLE ingestion_receipts CASCADE"))
    b = orders_batch()
    err = rejected(engine, b)
    assert err is not None
    # infra/schema failure should not be recorded as a payload rejection
    q = quarantine_rows(engine)
    assert len(q) == 0, "infrastructure/schema failure was quarantined as a rejected payload"


def test_13d_error_message_leaks_sql(engine):
    b = orders_batch(items=[item(prod="pX")])
    err = rejected(engine, b)
    msg = str(err)
    assert "INSERT INTO" not in msg and "[SQL:" not in msg, "raw SQL/params in exception message"
    q = quarantine_rows(engine)
    assert "INSERT INTO" not in q[0].rejection_reason, "raw SQL in quarantine reason"


def test_14_timezone_offset(engine):
    b = orders_batch(orders=[order_row(approved="2018-01-10T23:30:00-03:00", promised="2018-01-20")])
    ingest(engine, b)
    with engine.connect() as c:
        v = c.execute(text("SELECT approved_at AT TIME ZONE 'UTC' FROM orders")).scalar_one()
    assert v.isoformat() == "2018-01-11T02:30:00"


def test_14b_naive_timestamp_rejected(engine):
    b = orders_batch(orders=[order_row(approved="2018-01-10T12:00:00")])
    assert_rejected_clean(engine, b)
    b = orders_batch(batch_id="b2", available="2018-01-15T00:00:00")
    assert_rejected_clean(engine, b)


def test_14c_naive_as_of_rejected(engine):
    b = orders_batch()
    assert rejected(engine, b, as_of="2018-02-01T00:00:00") is not None


def test_15_concurrency_same_batch(engine):
    b = orders_batch()
    sha = digest(b)
    res, errs = [], []
    bar = threading.Barrier(4)

    def run():
        bar.wait()
        try:
            res.append(ingest_batch(engine, copy.deepcopy(b), as_of=AS_OF, expected_sha256=sha))
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=run) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, errs
    assert len({r["ingested_at"] for r in res}) == 1
    c = counts(engine)
    assert c["ingestion_receipts"] == 1 and c["orders"] == 1 and c["items"] == 1
    assert c["ingestion_quarantine"] == 0


def test_15b_concurrent_overlapping_dims_different_batches(engine):
    bs = [
        orders_batch(
            batch_id=f"b{i}", orders=[order_row(f"o{i}")], items=[item(f"o{i}")], payments=[pay(f"o{i}")]
        )
        for i in range(6)
    ]
    errs = []
    bar = threading.Barrier(6)

    def run(b):
        bar.wait()
        try:
            ingest_batch(engine, b, as_of=AS_OF, expected_sha256=digest(b))
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ts = [threading.Thread(target=run, args=(b,)) for b in bs]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs, errs
    assert counts(engine, ["orders", "ingestion_receipts"]) == {"orders": 6, "ingestion_receipts": 6}


# ---- extras ----
@pytest.mark.xfail(strict=True, reason="X1: ids outside [A-Za-z0-9][A-Za-z0-9_.-]* such as b:1 are rejected")
def test_x1_id_charset_matches_contract(engine):
    # CONTRACTS: IDs match [A-Za-z0-9][A-Za-z0-9_.-]* ; code SAFE_ID also allows ':'
    b = orders_batch(batch_id="b:1")
    assert_rejected_clean(engine, b)


def test_x2_order_batch_with_connection_in_transaction(engine):
    b = orders_batch()
    with engine.connect() as conn:
        conn.begin()
        err = None
        try:
            ingest_batch(conn, b, as_of=AS_OF, expected_sha256=digest(b))
        except Exception as e:  # noqa: BLE001
            err = e
    assert err is not None


def test_x3_connection_without_tx_works(engine):
    b = orders_batch()
    with engine.connect() as conn:
        r = ingest_batch(conn, b, as_of=AS_OF, expected_sha256=digest(b))
    assert r["batch_id"] == "b1"
    assert counts(engine, ["orders"]) == {"orders": 1}


def test_x4_promise_before_approval_local_date(engine):
    # approved 2018-01-11T01:30Z = 2018-01-10 local; promise 2018-01-10 ok, 2018-01-09 rejected
    ingest(
        engine, orders_batch(orders=[order_row(approved="2018-01-11T01:30:00+00:00", promised="2018-01-10")])
    )
    b = orders_batch(
        batch_id="b2",
        orders=[order_row("o2", approved="2018-01-11T01:30:00+00:00", promised="2018-01-09")],
        items=[item("o2")],
        payments=[pay("o2")],
    )
    assert_rejected_clean(engine, b)


def test_x5_order_batch_published_before_approval(engine):
    b = orders_batch(available="2018-01-09T00:00:00+00:00")
    assert_rejected_clean(engine, b)


def test_x6_order_without_payment_or_item(engine):
    assert_rejected_clean(
        engine,
        orders_batch(
            payments=[pay("o1")], orders=[order_row("o1"), order_row("o2")], items=[item("o1"), item("o2")]
        ),
    )
    assert_rejected_clean(engine, orders_batch(batch_id="b2", items=[], payments=[pay()]))


def test_x7_orders_batch_for_existing_order_same_content_new_batch_id(engine):
    ingest(engine, orders_batch())
    b = orders_batch(batch_id="b-other")
    assert_rejected_clean(engine, b)


def test_x8_replay_after_as_of_earlier_than_availability(engine):
    # S2: replaying an accepted batch with an earlier as_of is a no-op (receipt lookup precedes the future check)
    b = orders_batch()
    first = ingest(engine, b)
    before = counts(engine)
    assert ingest(engine, b, as_of="2018-01-01T00:00:00+00:00") == first
    assert counts(engine) == before
    assert not quarantine_rows(engine)


def test_x9_quarantine_when_payload_not_json(engine):
    err = None
    try:
        ingest_batch(engine, "not json{", as_of=AS_OF, expected_sha256="0" * 64)
    except Exception as e:  # noqa: BLE001
        err = e
    assert err is not None
    assert quarantine_rows(engine), "unparseable payload not preserved"


def test_x10_batch_id_case_hash_lock_collision_ok(engine):
    # hashtext() is 32-bit: not testable deterministically; just check different ids work
    ingest(engine, orders_batch("A1"))
