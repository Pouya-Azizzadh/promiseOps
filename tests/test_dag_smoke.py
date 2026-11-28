"""Every DAG file imports without Airflow, and the training DAG matches the worker's MLflow cutoff params."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from promiseops.contracts import instant
from promiseops.tracking import run_params

ROOT = Path(__file__).resolve().parents[1]
DAG_FILES = sorted((ROOT / "dags").glob("*.py"))


class FailNoRetry(Exception):
    pass


class _Task:
    """Stands in for airflow.sdk.task: @task, @task(...), @task.sensor(...), @task.short_circuit, ..."""

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    def __getattr__(self, _name):
        return self


def _load(monkeypatch, path):
    sdk = types.ModuleType("airflow.sdk")
    sdk.dag = lambda *a, **kw: lambda fn: lambda *x, **y: None  # the DAG body never runs
    sdk.task = _Task()
    sdk.get_current_context = dict
    exceptions = types.ModuleType("airflow.sdk.exceptions")
    exceptions.AirflowFailException = FailNoRetry
    monkeypatch.setitem(sys.modules, "airflow", types.ModuleType("airflow"))
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)
    monkeypatch.setitem(sys.modules, "airflow.sdk.exceptions", exceptions)
    spec = importlib.util.spec_from_file_location(f"dag_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", DAG_FILES, ids=lambda p: p.name)
def test_every_dag_file_imports(monkeypatch, path):
    assert path.stat().st_size > 0, f"{path.name} is empty"
    _load(monkeypatch, path)


def test_no_placeholder_build_file_is_committed():
    # CI writes promiseops_build.json next to the DAGs; a committed copy would only hold placeholders.
    assert not (ROOT / "dags" / "promiseops_build.json").exists()


def test_training_dag_cutoffs_match_the_worker_mlflow_params(monkeypatch):
    dag = _load(monkeypatch, ROOT / "dags" / "promiseops_training.py")
    release_cutoffs = {key: instant(value).isoformat() for key, value in dag.DEFAULT_CUTOFFS.items()}
    logged = run_params({"cutoffs": release_cutoffs, **_minimal_release()})
    for key, value in dag.DEFAULT_CUTOFFS.items():
        assert dag._canonical_cutoff(key, value) == logged[f"cutoff.{key}"]


def test_training_dag_readiness(monkeypatch):
    dag = _load(monkeypatch, ROOT / "dags" / "promiseops_training.py")

    def run(status, gate):
        return {
            "info": {"run_id": "r1", "status": status},
            "data": {"tags": [{"key": "gate_decision", "value": gate}]},
        }

    version = {"name": dag.REGISTERED_MODEL, "run_id": "r1", "version": "3"}
    assert dag._readiness(None, [])[0] is False
    assert dag._readiness(run("RUNNING", "accept"), [])[0] is False
    assert dag._readiness(run("FINISHED", "accept"), [])[0] is False
    assert dag._readiness(run("FINISHED", "accept"), [version])[0] is True
    assert dag._readiness(run("FINISHED", "reject"), [])[0] is True
    with pytest.raises(FailNoRetry):
        dag._readiness(run("FAILED", "accept"), [])


def _minimal_release():
    return {
        "approach": "logistic_regression",
        "maturity_days": 30,
        "train": {"n": 1, "prevalence": 0.5},
        "validation": {"n": 1, "prevalence": 0.5},
        "dataset": {"batches": 1},
        "software": {},
    }
