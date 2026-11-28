"""Helpers of dags/promiseops_monitoring.py without Airflow: airflow.sdk is stubbed, the DAG body never runs."""

import importlib.util
import io
import sys
import time
import types
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]


class FailNoRetry(Exception):
    pass


def _decorator(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


@pytest.fixture
def dag(monkeypatch):
    sdk = types.ModuleType("airflow.sdk")
    captured = {}

    def fake_dag(**kwargs):
        captured.update(kwargs)
        return lambda fn: lambda: None

    sdk.dag = fake_dag
    sdk.task = _decorator
    sdk.task.sensor = _decorator
    sdk.task.short_circuit = _decorator
    sdk.get_current_context = dict
    exceptions = types.ModuleType("airflow.sdk.exceptions")
    exceptions.AirflowFailException = FailNoRetry
    monkeypatch.setitem(sys.modules, "airflow", types.ModuleType("airflow"))
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)
    monkeypatch.setitem(sys.modules, "airflow.sdk.exceptions", exceptions)
    spec = importlib.util.spec_from_file_location(
        "monitoring_dag", ROOT / "dags" / "promiseops_monitoring.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.captured = captured
    return module


def run(status="FINISHED", tags=None, run_id="r1"):
    return {
        "info": {"run_id": run_id, "status": status},
        "data": {"tags": [{"key": k, "value": v} for k, v in (tags or {}).items()]},
    }


def test_dag_settings_match_the_contract(dag):
    assert dag.captured["dag_id"] == "promiseops_monitoring"
    assert dag.captured["schedule"] == "@daily" and dag.captured["max_active_runs"] == 1
    assert set(dag.captured["params"]) == {"train_end", "validation_end", "as_of", "force"}
    assert dag.captured["params"] == {**dag.DEFAULT_CUTOFFS, "force": False}


@pytest.mark.parametrize("code", [404, 500])
def test_experiment_404_is_not_yet_other_errors_raise(dag, monkeypatch, code):
    def fail(*_a, **_k):
        raise HTTPError("http://mlflow", code, "x", {}, io.BytesIO())

    monkeypatch.setattr(dag, "_mlflow", fail)
    if code == 404:
        assert dag._experiment() is None
        assert dag._find({"source_commit": "a" * 40, "since_ms": 1}) is None
    else:
        with pytest.raises(HTTPError):
            dag._experiment()


def test_find_filters_by_mode_commit_and_start(dag, monkeypatch):
    calls = []

    def fake(path, body=None, method=None):
        calls.append((path, body))
        if path.startswith("experiments"):
            return {"experiment": {"experiment_id": "7"}}
        return {"runs": [run(run_id="new"), run(run_id="old")]}

    monkeypatch.setattr(dag, "_mlflow", fake)
    assert dag._find({"source_commit": "a" * 40, "since_ms": 123})["info"]["run_id"] == "new"
    body = calls[-1][1]
    assert body["experiment_ids"] == ["7"]
    assert (
        "tags.mode = 'monitor'" in body["filter"] and f"tags.source_commit = '{'a' * 40}'" in body["filter"]
    )
    assert "start_time >= 123" in body["filter"]


def test_since_ms_is_stable_and_has_skew_margin(dag):
    start = datetime(2026, 11, 12, 12, 0, tzinfo=UTC)
    dag_run = types.SimpleNamespace(start_date=start, run_after=None)
    assert dag._since_ms(dag_run) == int(start.timestamp() * 1000) - dag.SKEW_MS
    assert dag._since_ms(types.SimpleNamespace(start_date=None, run_after=start)) == dag._since_ms(dag_run)


@pytest.mark.parametrize(
    ("candidate", "ready"),
    [
        (None, False),
        (run(status="RUNNING"), False),
        (run(tags={"retrain_status": "pending"}), False),  # recommended, fit still running
        (run(tags={"retrain_status": "not_recommended"}), True),
        (run(tags={"retrain_status": "retrained"}), True),
        (run(tags={"retrain_status": "insufficient_cohort"}), True),
        (run(), True),
    ],
)
def test_readiness(dag, candidate, ready):
    assert dag._readiness(candidate)[0] is ready


@pytest.mark.parametrize("status", ["FAILED", "KILLED"])
def test_failed_monitor_run_fails_without_retry(dag, status):
    with pytest.raises(FailNoRetry, match=status):
        dag._readiness(run(status=status))


def test_failed_retraining_fails_without_retry(dag):
    with pytest.raises(FailNoRetry, match="retraining failed"):
        dag._readiness(run(tags={"retrain_status": "failed"}))


COMMIT = "a" * 40
MODEL = "logistic_regression-947c2e936b14"
BUILD = {"source_commit": COMMIT, "incumbent_model_version": MODEL}
OLD_BUILD = {"source_commit": COMMIT}  # a build file published before incumbent_model_version existed
AS_OF_UTC = "2018-06-30T02:59:59+00:00"


def monitor_run(status="FINISHED", as_of=AS_OF_UTC, run_id="m1", age_s=60):
    found = run(status=status, run_id=run_id)
    found["info"]["start_time"] = int((time.time() - age_s) * 1000)
    found["data"]["params"] = [{"key": "as_of", "value": as_of}]
    return found


@pytest.fixture
def mlflow(dag, monkeypatch):
    """Fake MLflow answering experiment lookups and run searches with `runs`; records the search bodies."""
    state = {"runs": [], "searches": []}

    def fake(path, body=None, method=None):
        if path.startswith("experiments"):
            return {"experiment": {"experiment_id": "7"}}
        state["searches"].append(body)
        return {"runs": state["runs"]}

    monkeypatch.setattr(dag, "_mlflow", fake)
    monkeypatch.setattr(dag, "_mlflow_base", lambda: "http://mlflow")
    return state


def test_canonical_as_of_is_the_workers_utc_form(dag):
    assert dag._canonical_as_of(dag.DEFAULT_CUTOFFS["as_of"]) == AS_OF_UTC
    assert dag._canonical_as_of(AS_OF_UTC) == AS_OF_UTC
    with pytest.raises(ValueError):
        dag._canonical_as_of("2018-06-30T00:00:00")


def test_already_monitored_searches_by_mode_model_and_as_of(dag, mlflow):
    mlflow["runs"] = [monitor_run()]
    assert dag._already_monitored(BUILD, dag.DEFAULT_CUTOFFS["as_of"])["info"]["run_id"] == "m1"
    body = mlflow["searches"][-1]
    assert body["experiment_ids"] == ["7"]
    assert "tags.mode = 'monitor'" in body["filter"] and f"tags.model_version = '{MODEL}'" in body["filter"]
    assert "source_commit" not in body["filter"]
    assert f"params.as_of = '{AS_OF_UTC}'" in body["filter"]


def test_an_older_build_file_falls_back_to_the_commit(dag, mlflow):
    dag._already_monitored(OLD_BUILD, dag.DEFAULT_CUTOFFS["as_of"])
    assert f"tags.source_commit = '{COMMIT}'" in mlflow["searches"][-1]["filter"]


def test_a_run_left_running_past_the_sensor_timeout_does_not_count(dag, mlflow):
    """A worker killed without closing its MLflow run must not block monitoring for ever."""
    mlflow["runs"] = [monitor_run(status="RUNNING", age_s=dag.SENSOR_TIMEOUT_S + 600)]
    assert dag._already_monitored(BUILD, dag.DEFAULT_CUTOFFS["as_of"]) is None
    mlflow["runs"] = [monitor_run(status="FINISHED", age_s=30 * 24 * 3600)]
    assert dag._already_monitored(BUILD, dag.DEFAULT_CUTOFFS["as_of"])["info"]["run_id"] == "m1"


@pytest.mark.parametrize("bad", ["v4", "logistic_regression-947c2e936b14' or tags.mode = 'monitor", 4, ""])
def test_an_invalid_incumbent_model_version_fails_without_retry(dag, mlflow, bad):
    with pytest.raises(FailNoRetry, match="incumbent_model_version"):
        dag._should_monitor(
            {**dag.DEFAULT_CUTOFFS, "force": False}, {**BUILD, "incumbent_model_version": bad}
        )
    assert mlflow["searches"] == []


def test_a_new_build_with_the_same_incumbent_skips(dag, mlflow):
    """A docs-only merge: new commit, same model. The earlier monitor run of that model still covers it."""
    mlflow["runs"] = [monitor_run()]
    proceed, reason = dag._should_monitor(
        {**dag.DEFAULT_CUTOFFS, "force": False}, {"source_commit": "b" * 40, "incumbent_model_version": MODEL}
    )
    assert proceed is False
    assert f"model_version {MODEL}" in reason and "skipping" in reason


def test_already_monitored_without_an_experiment_is_none(dag, monkeypatch):
    def missing(*_a, **_k):
        raise HTTPError("http://mlflow", 404, "x", {}, io.BytesIO())

    monkeypatch.setattr(dag, "_mlflow", missing)
    assert dag._already_monitored(BUILD, dag.DEFAULT_CUTOFFS["as_of"]) is None


@pytest.mark.parametrize(
    "candidate",
    [
        monitor_run(status="FAILED"),
        monitor_run(status="KILLED"),
        monitor_run(as_of="2018-05-31T02:59:59+00:00"),
    ],
)
def test_failed_or_other_as_of_runs_do_not_count_as_monitored(dag, mlflow, candidate):
    mlflow["runs"] = [candidate]
    assert dag._already_monitored(BUILD, dag.DEFAULT_CUTOFFS["as_of"]) is None


@pytest.mark.parametrize("status", ["RUNNING", "FINISHED"])
def test_matching_run_skips_the_scheduled_run(dag, mlflow, status):
    mlflow["runs"] = [monitor_run(status=status)]
    proceed, reason = dag._should_monitor({**dag.DEFAULT_CUTOFFS, "force": False}, BUILD)
    assert proceed is False
    assert "m1" in reason and "skipping" in reason


def test_force_runs_even_with_a_matching_run(dag, mlflow):
    mlflow["runs"] = [monitor_run()]
    assert dag._should_monitor({**dag.DEFAULT_CUTOFFS, "force": True}, BUILD)[0] is True
    assert mlflow["searches"] == []


def test_no_matching_run_monitors(dag, mlflow):
    assert dag._should_monitor({**dag.DEFAULT_CUTOFFS, "force": False}, BUILD)[0] is True


def test_missing_mlflow_uri_monitors_and_leaves_the_sensor_to_complain(dag, monkeypatch):
    monkeypatch.setattr(dag, "_mlflow_base", lambda: None)
    assert dag._should_monitor({**dag.DEFAULT_CUTOFFS}, BUILD)[0] is True
