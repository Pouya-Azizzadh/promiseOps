"""Helpers of dags/promiseops_e2e_test.py without Airflow: airflow.sdk is stubbed, the DAG body never runs."""

import importlib.util
import io
import os
import sys
import types
import uuid
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]
DDL = ROOT / "sql" / "001_initial_schema.sql"


class FailNoRetry(Exception):
    pass


def _decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _load_dag_module(monkeypatch):
    sdk = types.ModuleType("airflow.sdk")
    sdk.dag = lambda **kw: lambda fn: lambda: None  # the DAG body is never executed
    sdk.task = _decorator
    sdk.task.sensor = _decorator
    sdk.get_current_context = dict
    exceptions = types.ModuleType("airflow.sdk.exceptions")
    exceptions.AirflowFailException = FailNoRetry
    monkeypatch.setitem(sys.modules, "airflow", types.ModuleType("airflow"))
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)
    monkeypatch.setitem(sys.modules, "airflow.sdk.exceptions", exceptions)
    spec = importlib.util.spec_from_file_location("e2e_dag", ROOT / "dags" / "promiseops_e2e_test.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def dag(monkeypatch):
    return _load_dag_module(monkeypatch)


def run(run_id="r1", status="FINISHED", gate="accept", claimed_by=None):
    tags = [{"key": "gate_decision", "value": gate}]
    if claimed_by:
        tags.append({"key": "airflow_run_id", "value": claimed_by})
    return {"info": {"run_id": run_id, "status": status}, "data": {"tags": tags}}


def test_feed_path_encodes_as_of(dag):
    assert dag._feed_path("") == "/feed"
    assert dag._feed_path("2018-03-01T00:00:00+00:00") == "/feed?as_of=2018-03-01T00%3A00%3A00%2B00%3A00"


def test_feed_entries_shapes(dag):
    assert dag._feed_entries([{"file": "a"}]) == [{"file": "a"}]
    assert dag._feed_entries({"as_of": "x", "entries": [{"file": "b"}]}) == [{"file": "b"}]
    with pytest.raises(ValueError, match="unexpected /feed shape"):
        dag._feed_entries({"as_of": "x"})


@pytest.mark.parametrize("code", [404, 500])
def test_experiment_404_is_not_yet_other_errors_raise(dag, monkeypatch, code):
    def fail(*_a, **_k):
        raise HTTPError("http://mlflow", code, "x", {}, io.BytesIO())

    monkeypatch.setattr(dag, "_mlflow", fail)
    if code == 404:
        assert dag._experiment() is None
    else:
        with pytest.raises(HTTPError):
            dag._experiment()


def test_team_code_zip_found_beside_the_dag(dag, monkeypatch, tmp_path):
    dags = tmp_path / "dags"
    dags.mkdir()
    (dags / "promiseops.zip").write_bytes(b"PK")
    monkeypatch.setattr(dag, "DAG_DIR", dags)
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert dag._use_team_code() == dags / "promiseops.zip"
    assert sys.path[0] == str(dags / "promiseops.zip")


def test_since_ms_is_stable_and_has_skew_margin(dag):
    start = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    dag_run = types.SimpleNamespace(start_date=start, run_after=None)
    assert dag._since_ms(dag_run) == int(start.timestamp() * 1000) - dag.SKEW_MS
    assert dag._since_ms(dag_run) == dag._since_ms(dag_run)
    assert dag._since_ms(types.SimpleNamespace(start_date=None, run_after=start)) == dag._since_ms(dag_run)


def test_pick_run_skips_runs_claimed_by_other_dag_runs(dag):
    runs = [run("new", claimed_by="other"), run("mine", claimed_by="me"), run("free")]
    assert dag._pick_run(runs, "me")["info"]["run_id"] == "mine"
    assert dag._pick_run(runs[2:], "me")["info"]["run_id"] == "free"
    assert dag._pick_run(runs[:1], "me") is None


@pytest.mark.parametrize(
    ("candidate", "versions", "ready"),
    [
        (None, [], False),
        (run(status="RUNNING"), [], False),
        (run(gate="accept"), [], False),  # registered after the run closes
        (run(gate="accept"), [{"name": "m", "version": "1"}], True),
        (run(gate="reject"), [], True),  # rejection is a valid outcome: nothing to register
    ],
)
def test_readiness(dag, candidate, versions, ready):
    assert dag._readiness(candidate, versions)[0] is ready


@pytest.mark.parametrize("status", ["FAILED", "KILLED"])
def test_failed_worker_run_fails_without_retry(dag, status):
    with pytest.raises(FailNoRetry, match=status):
        dag._readiness(run(status=status), [])


URL = os.environ.get("PROMISEOPS_TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL integration tests")
def test_apply_schema_on_empty_schema_is_idempotent(dag, tmp_path):
    from sqlalchemy import create_engine, inspect, text

    from promiseops.db import normalize_database_url

    url = normalize_database_url(URL)
    zip_path = tmp_path / "promiseops.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("sql/001_initial_schema.sql", DDL.read_text())
    creates = DDL.read_text().count("CREATE ")
    admin = create_engine(url)
    schema = "dag_" + uuid.uuid4().hex[:12]
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(url, connect_args={"options": f"-csearch_path={schema}"})
    try:
        assert dag._apply_schema(engine, zip_path) == creates
        assert dag._apply_schema(engine, zip_path) == creates
        assert {"orders", "ingestion_receipts"} <= set(inspect(engine).get_table_names(schema=schema))
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()
