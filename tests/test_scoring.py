"""Batch scoring: pure helpers always; the cohort, storage and CLI against PostgreSQL when configured."""

import json
import os
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dummy_bundle import write_dummy_bundle
from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine, text

from promiseops import cli
from promiseops.api.bundle import Bundle, load_bundle
from promiseops.contracts import digest
from promiseops.data import ingest_batch
from promiseops.scoring import (
    batch_request_id,
    cohort_hash,
    data_clock,
    predict_risks,
    rank_top,
    score_batch,
    top_k,
)

ROOT = Path(__file__).resolve().parents[1]
URL = os.getenv("PROMISEOPS_TEST_DATABASE_URL")
needs_pg = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL integration tests"
)
AS_OF = datetime(2017, 2, 1, tzinfo=UTC)


@pytest.mark.parametrize("n,k", [(0, 0), (1, 1), (9, 1), (10, 1), (11, 2), (100, 10), (101, 11)])
def test_top_k_is_ceil_of_a_tenth(n, k):
    assert top_k(n) == k


def test_rank_sorts_by_risk_then_order_id():
    scores = {"b": 0.5, "a": 0.5, "c": 0.9, "d": 0.1}
    top = rank_top(scores, 3)
    assert [t["order_id"] for t in top] == ["c", "a", "b"]
    assert [t["rank"] for t in top] == [1, 2, 3]


def test_cohort_hash_ignores_order_and_changes_with_members():
    assert cohort_hash(["b", "a"]) == cohort_hash(["a", "b"])
    assert cohort_hash(["a", "b"]) != cohort_hash(["a", "c"])
    assert len(cohort_hash([])) == 64


def test_request_id_depends_on_model_time_and_order():
    base = batch_request_id("m1", AS_OF, "o1")
    assert base.startswith("batch-") and len(base) == 46
    assert base == batch_request_id("m1", AS_OF.astimezone(UTC), "o1")
    assert len({base, batch_request_id("m2", AS_OF, "o1"), batch_request_id("m1", AS_OF, "o2")}) == 3


def _real_bundle():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=200), "z": rng.normal(size=200)})
    y = (X["x"] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    model = LogisticRegression().fit(X, y)
    return Bundle(model=model, model_version="v", model_sha256="s" * 64, feature_names=("x", "z")), X


def test_vectorized_risk_equals_predict_risk_row_by_row():
    bundle, X = _real_bundle()
    frame = X.head(30)
    vector = predict_risks(bundle, frame)
    single = [bundle.predict_risk(frame.iloc[[i]]) for i in range(len(frame))]
    assert vector.tolist() == pytest.approx(single, abs=0, rel=1e-12)


def test_vectorized_risk_refuses_non_finite():
    class Bad:
        classes_ = (0, 1)

        def predict_proba(self, frame):
            return np.array([[0.5, np.nan]])

    bundle = Bundle(model=Bad(), model_version="v", model_sha256="s", feature_names=("x",))
    with pytest.raises(ValueError):
        predict_risks(bundle, pd.DataFrame({"x": [1.0]}))


def test_cli_without_database_url_exits_2(monkeypatch):
    monkeypatch.delenv("PROMISEOPS_DATABASE_URL", raising=False)
    assert cli.main(["score"]) == 2


def test_cli_bad_arguments_exit_2(monkeypatch):
    monkeypatch.setenv("PROMISEOPS_DATABASE_URL", "sqlite://")
    assert cli.main(["score", "--as-of", "2017-02-01T00:00:00"]) == 2
    assert cli.main(["score", "--window-hours", "0"]) == 2
    assert cli.main(["score", "--bogus"]) == 2
    assert cli.main([]) == 2


def test_cli_data_clock_needs_a_database_and_a_valid_bundle(monkeypatch, tmp_path):
    monkeypatch.delenv("PROMISEOPS_DATABASE_URL", raising=False)
    assert cli.main(["score", "--as-of", "data"]) == 2
    monkeypatch.setenv("PROMISEOPS_DATABASE_URL", "sqlite://")
    assert cli.main(["score", "--as-of", "data", "--release-dir", str(tmp_path / "missing")]) == 3


def test_cli_without_a_valid_bundle_exits_3(monkeypatch, tmp_path):
    monkeypatch.setenv("PROMISEOPS_DATABASE_URL", "sqlite://")
    assert cli.main(["score", "--release-dir", str(tmp_path / "missing")]) == 3


# --- PostgreSQL ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pg():
    schema = "test_score_" + uuid.uuid4().hex[:12]
    admin = create_engine(URL)
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(URL, connect_args={"options": f"-csearch_path={schema}"})
    ddl = (ROOT / "sql" / "001_initial_schema.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", "")
    try:
        with engine.begin() as conn:
            for statement in ddl.split(";"):
                if statement.strip():
                    conn.exec_driver_sql(statement)
        for name in ("synthetic-orders.json", "synthetic-outcomes.json"):
            payload = (ROOT / "fixtures" / name).read_text(encoding="utf-8")
            ingest_batch(
                engine,
                payload,
                as_of="2018-01-01T00:00:00+00:00",
                expected_sha256=digest(json.loads(payload)),
            )
        yield engine, schema
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


@pytest.fixture
def release(tmp_path):
    write_dummy_bundle(tmp_path / "release", prevalence=0.1)
    bundle = load_bundle(tmp_path / "release")
    assert bundle is not None
    return tmp_path / "release", bundle


@pytest.fixture(autouse=True)
def clean_predictions(request):
    if "pg" not in request.fixturenames:
        yield
        return
    engine, _ = request.getfixturevalue("pg")
    from promiseops.api.store import ensure_schema

    ensure_schema(engine)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM predictions"))
    yield


def _approved_in(engine, start, end):
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT order_id FROM orders WHERE approved_at > :a AND approved_at <= :b ORDER BY order_id"
            ),
            {"a": start, "b": end},
        )
        return [r[0] for r in rows]


@needs_pg
def test_scores_only_newly_released_orders_and_stores_them(pg, release):
    engine, _ = pg
    _, bundle = release
    result = score_batch(engine, bundle, as_of=AS_OF, window_hours=24 * 14)
    start = datetime(2017, 1, 18, tzinfo=UTC)
    expected = _approved_in(engine, start, AS_OF)
    assert 0 < len(expected) < 300
    assert result["schema_version"] == "1.0"
    assert result["cohort"]["size"] == result["scored"] == len(expected)
    assert result["cohort"]["hash"] == cohort_hash(expected)
    assert result["k"] == top_k(len(expected)) == len(result["top"])
    assert result["model_version"] == bundle.model_version
    # a constant model ties everything, so the top list is the smallest order ids
    assert [t["order_id"] for t in result["top"]] == expected[: result["k"]]
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT order_id, source, request_id, response_json FROM predictions")
        ).fetchall()
    assert sorted(r.order_id for r in rows) == expected
    assert {r.source for r in rows} == {"batch"}
    body = json.loads(rows[0].response_json)
    assert set(body) == {"order_id", "request_id", "risk_probability", "model_version"}
    assert body["request_id"] == rows[0].request_id


@needs_pg
def test_rerun_is_idempotent(pg, release):
    engine, _ = pg
    _, bundle = release
    first = score_batch(engine, bundle, as_of=AS_OF, window_hours=24 * 14)
    second = score_batch(engine, bundle, as_of=AS_OF, window_hours=24 * 14)
    assert first == second
    with engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM predictions")).scalar_one() == first["scored"]


@needs_pg
def test_empty_cohort_is_a_valid_result(pg, release):
    engine, _ = pg
    _, bundle = release
    result = score_batch(engine, bundle, as_of=datetime(2016, 1, 1, tzinfo=UTC))
    assert (result["scored"], result["k"], result["top"], result["cohort"]["size"]) == (0, 0, [], 0)
    assert result["cohort"]["hash"] == cohort_hash([])


@needs_pg
def test_cli_prints_one_json_line_and_writes_output(pg, release, monkeypatch, capsys, tmp_path):
    engine, schema = pg
    release_dir, bundle = release
    monkeypatch.setenv(
        "PROMISEOPS_DATABASE_URL", URL + ("&" if "?" in URL else "?") + f"options=-csearch_path%3D{schema}"
    )
    out = tmp_path / "result.json"
    code = cli.main(
        [
            "score",
            "--as-of",
            "2017-02-01T00:00:00+00:00",
            "--window-hours",
            "336",
            "--release-dir",
            str(release_dir),
            "--output",
            str(out),
        ]
    )
    assert code == 0
    stdout = capsys.readouterr().out
    assert stdout.count("\n") == 1
    printed = json.loads(stdout)
    assert json.loads(out.read_text()) == printed
    assert printed == score_batch(engine, bundle, as_of=AS_OF, window_hours=336)


@contextmanager
def no_orders_receipts(engine):
    """Temporarily remove the orders receipts, restoring them afterwards."""
    with engine.begin() as conn:
        saved = conn.execute(text("SELECT * FROM ingestion_receipts WHERE kind = 'orders'")).fetchall()
        conn.execute(text("DELETE FROM ingestion_receipts WHERE kind = 'orders'"))
    try:
        yield
    finally:
        with engine.begin() as conn:
            for row in saved:
                conn.execute(
                    text(
                        "INSERT INTO ingestion_receipts (batch_id, payload_sha256, kind, available_at, ingested_at) "
                        "VALUES (:batch_id, :payload_sha256, :kind, :available_at, :ingested_at)"
                    ),
                    row._asdict(),
                )


def _receipts(engine):
    with engine.connect() as conn:
        return conn.execute(
            text("SELECT kind, available_at FROM ingestion_receipts ORDER BY available_at")
        ).fetchall()


@needs_pg
def test_data_clock_is_the_newest_orders_receipt(pg):
    engine, _ = pg
    receipts = _receipts(engine)
    newest_orders = max(r.available_at for r in receipts if r.kind == "orders")
    with engine.connect() as conn:
        clock = data_clock(conn)
    assert clock == newest_orders and clock.tzinfo is not None and clock.utcoffset().total_seconds() == 0
    # outcomes receipts never move the clock
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO ingestion_receipts (batch_id, payload_sha256, kind, available_at) "
                "VALUES ('outcomes-late', :sha, 'outcomes', :at)"
            ),
            {"sha": "a" * 64, "at": newest_orders.replace(year=newest_orders.year + 1)},
        )
    try:
        with engine.connect() as conn:
            assert data_clock(conn) == newest_orders
    finally:
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM ingestion_receipts WHERE batch_id = 'outcomes-late'"))


@needs_pg
def test_data_clock_is_none_without_orders_receipts(pg):
    engine, _ = pg
    with no_orders_receipts(engine), engine.connect() as conn:
        assert data_clock(conn) is None


def _pg_url(monkeypatch, schema):
    monkeypatch.setenv(
        "PROMISEOPS_DATABASE_URL", URL + ("&" if "?" in URL else "?") + f"options=-csearch_path%3D{schema}"
    )


@needs_pg
def test_cli_data_clock_scores_at_the_newest_orders_batch(pg, release, monkeypatch, capsys):
    engine, schema = pg
    release_dir, bundle = release
    _pg_url(monkeypatch, schema)
    with engine.connect() as conn:
        clock = data_clock(conn)
    assert (
        cli.main(["score", "--as-of", "data", "--window-hours", "336", "--release-dir", str(release_dir)])
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["as_of"] == clock.isoformat()
    assert printed == score_batch(engine, bundle, as_of=clock, window_hours=336)
    assert printed["scored"] > 0


@needs_pg
def test_cli_data_clock_also_reads_the_environment(pg, release, monkeypatch, capsys):
    engine, schema = pg
    release_dir, _ = release
    _pg_url(monkeypatch, schema)
    monkeypatch.setenv("PROMISEOPS_AS_OF", "data")
    with engine.connect() as conn:
        clock = data_clock(conn)
    assert cli.main(["score", "--release-dir", str(release_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["as_of"] == clock.isoformat()


@needs_pg
def test_cli_data_clock_without_orders_receipts_exits_2(pg, release, monkeypatch, capsys):
    engine, schema = pg
    release_dir, _ = release
    _pg_url(monkeypatch, schema)
    with no_orders_receipts(engine):
        assert cli.main(["score", "--as-of", "data", "--release-dir", str(release_dir)]) == 2
    assert capsys.readouterr().out == ""


@needs_pg
def test_cli_explicit_timestamp_ignores_the_data_clock(pg, release, monkeypatch, capsys):
    _, schema = pg
    release_dir, _ = release
    _pg_url(monkeypatch, schema)
    assert cli.main(["score", "--as-of", "2017-02-01T00:00:00+00:00", "--release-dir", str(release_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["as_of"] == AS_OF.isoformat()
