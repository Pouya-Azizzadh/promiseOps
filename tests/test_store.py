import sys
from datetime import UTC, datetime, timedelta, timezone

import pandas as pd
import pytest
from sqlalchemy import insert, inspect

from promiseops.api import store
from promiseops.api.features import default_feature_provider, feature_row

AS_OF = datetime(2018, 1, 15, 8, 30, tzinfo=UTC)
META = {"model_sha256": "a" * 64, "risk_probability": 0.25, "as_of": AS_OF}


@pytest.fixture
def engine(tmp_path):
    eng = store.create_db_engine(f"sqlite:///{tmp_path / 't.db'}")
    yield eng
    eng.dispose()


def add_order(engine, order_id, approved_naive_utc):
    store.orders.metadata.create_all(engine, checkfirst=True)
    with engine.begin() as conn:
        conn.execute(insert(store.orders).values(order_id=order_id, approved_at=approved_naive_utc))


def test_ensure_schema_idempotent_and_no_orders(engine):
    store.ensure_schema(engine)
    store.ensure_schema(engine)
    tables = inspect(engine).get_table_names()
    assert store.PREDICTIONS_TABLE in tables
    assert store.ORDERS_TABLE not in tables


def test_order_is_released(engine):
    t = datetime(2026, 5, 1, 12, 0)
    add_order(engine, "a", t)
    with engine.connect() as conn:
        at = t.replace(tzinfo=UTC)
        assert store.order_is_released(conn, "a", at + timedelta(seconds=1))
        assert store.order_is_released(conn, "a", at)
        assert not store.order_is_released(conn, "a", at - timedelta(seconds=1))
        assert not store.order_is_released(conn, "nope", at)


def test_order_is_released_non_utc_offset(engine):
    add_order(engine, "a", datetime(2026, 5, 1, 12, 0))
    tz = timezone(timedelta(hours=3, minutes=30))
    with engine.connect() as conn:
        # 15:00+03:30 is 11:30Z: before approval. A naive string compare would say released.
        assert not store.order_is_released(conn, "a", datetime(2026, 5, 1, 15, 0, tzinfo=tz))
        # 15:30+03:30 is 12:00Z: exactly at approval.
        assert store.order_is_released(conn, "a", datetime(2026, 5, 1, 15, 30, tzinfo=tz))
        # 11:00-03:30 is 14:30Z: released, though the local clock reads before 12:00.
        late = timezone(timedelta(hours=-3, minutes=-30))
        assert store.order_is_released(conn, "a", datetime(2026, 5, 1, 11, 0, tzinfo=late))


def test_save_and_find(engine):
    store.ensure_schema(engine)
    raw = '{"b": 1,  "a": [1, 2],"z":"é"}'
    with engine.begin() as conn:
        assert store.find_prediction(conn, "r1") is None
        first = store.save_prediction(
            conn, request_id="r1", order_id="o1", response_json=raw, model_version="v1", **META
        )
    assert first == store.StoredPrediction("o1", raw, "v1")
    with engine.begin() as conn:
        again = store.save_prediction(
            conn, request_id="r1", order_id="o2", response_json='{"x":1}', model_version="v2", **META
        )
    assert again == first
    with engine.connect() as conn:
        found = store.find_prediction(conn, "r1")
        assert found == first
        assert found.response_json == raw
        assert store.find_prediction(conn, "missing") is None


def test_extra_columns_stored(engine):
    store.ensure_schema(engine)
    with engine.begin() as conn:
        store.save_prediction(
            conn, request_id="r1", order_id="o1", response_json="{}", model_version="v", **META
        )
        store.save_prediction(
            conn,
            request_id="r2",
            order_id="o2",
            response_json="{}",
            model_version="v",
            source="batch",
            **META,
        )
    with engine.connect() as conn:
        rows = {r.request_id: r for r in conn.execute(store.predictions.select())}
    assert rows["r1"].source == "api" and rows["r2"].source == "batch"
    assert rows["r1"].model_sha256 == "a" * 64 and rows["r1"].risk_probability == 0.25
    assert rows["r1"].as_of.replace(tzinfo=None) == AS_OF.replace(tzinfo=None)


def test_unknown_source_rejected(engine):
    store.ensure_schema(engine)
    with engine.begin() as conn, pytest.raises(ValueError):
        store.save_prediction(
            conn, request_id="r1", order_id="o1", response_json="{}", model_version="v", source="x", **META
        )


def test_concurrent_writers_same_request(tmp_path):
    url = f"sqlite:///{tmp_path / 't.db'}"
    e1, e2 = store.create_db_engine(url), store.create_db_engine(url)
    try:
        store.ensure_schema(e1)
        with e1.begin() as c1:
            r1 = store.save_prediction(
                c1, request_id="r", order_id="o1", response_json="A", model_version="v", **META
            )
        with e2.begin() as c2:
            r2 = store.save_prediction(
                c2, request_id="r", order_id="o2", response_json="B", model_version="v", **META
            )
        assert r1 == r2 == store.StoredPrediction("o1", "A", "v")
        with e1.connect() as conn:
            count = conn.execute(store.predictions.select()).fetchall()
        assert len(count) == 1
    finally:
        e1.dispose()
        e2.dispose()


def test_feature_row_shapes():
    col = pd.DataFrame({"order_id": ["a", "b"], "x": [1, 2]})
    row = feature_row(col, "b")
    assert row is not None and len(row) == 1 and row["x"].iloc[0] == 2
    idx = pd.DataFrame({"x": [1, 2]}, index=pd.Index(["a", "b"], name="order_id"))
    row = feature_row(idx, "a")
    assert row is not None and row["x"].iloc[0] == 1
    assert feature_row(col, "zzz") is None
    assert feature_row(idx, "zzz") is None
    with pytest.raises(ValueError):
        feature_row(pd.DataFrame({"order_id": ["a", "a"], "x": [1, 2]}), "a")


def test_default_feature_provider_delegates(monkeypatch):
    import promiseops.data  # noqa: F401

    calls = []
    frame = pd.DataFrame({"order_id": ["a"], "x": [1]})

    def fake(connection, order_ids, **kwargs):
        calls.append((connection, order_ids, kwargs))
        return frame

    monkeypatch.setattr(sys.modules["promiseops.data"], "build_features", fake)
    as_of = datetime(2026, 5, 1, tzinfo=UTC)
    out = default_feature_provider("CONN", ["a"], as_of)
    assert out is frame
    assert calls == [("CONN", ["a"], {"as_of": as_of})]
