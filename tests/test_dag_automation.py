"""Automation logic of the training and ingestion DAGs without Airflow: airflow.sdk is stubbed."""

import importlib.util
import io
import json
import sys
import types
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
CODE_HASH = "c" * 64
COMMIT = "a" * 40
IMAGE = "registry.example/g01/app/worker@sha256:" + "0" * 64


class FailNoRetry(Exception):
    pass


class _Task:
    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

    def __getattr__(self, _name):
        return self


def _load(monkeypatch, filename):
    sdk = types.ModuleType("airflow.sdk")
    sdk.dag = lambda **kw: lambda fn: lambda: None
    sdk.task = _Task()
    sdk.get_current_context = dict
    exceptions = types.ModuleType("airflow.sdk.exceptions")
    exceptions.AirflowFailException = FailNoRetry
    monkeypatch.setitem(sys.modules, "airflow", types.ModuleType("airflow"))
    monkeypatch.setitem(sys.modules, "airflow.sdk", sdk)
    monkeypatch.setitem(sys.modules, "airflow.sdk.exceptions", exceptions)
    spec = importlib.util.spec_from_file_location(f"auto_{filename}", ROOT / "dags" / f"{filename}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def training(monkeypatch):
    return _load(monkeypatch, "promiseops_training")


@pytest.fixture
def ingestion(monkeypatch):
    return _load(monkeypatch, "promiseops_ingestion")


def http_error(code):
    return HTTPError("http://gw", code, "x", {}, io.BytesIO(b"{}"))


# --- training: skip decision -------------------------------------------------


def mlflow_run(status="FINISHED", hash_tag=CODE_HASH):
    from_defaults = {
        "train_end": "2018-01-31T23:59:59-03:00",
        "validation_end": "2018-04-30T23:59:59-03:00",
        "as_of": "2018-06-29T23:59:59-03:00",
    }
    return from_defaults, {
        "info": {"run_id": "r1", "status": status},
        "data": {"tags": [{"key": "training_code_sha256", "value": hash_tag}], "params": []},
    }


@pytest.fixture
def decide(training, monkeypatch):
    """Run the skip decision against fake MLflow runs; return (module, callable)."""

    def go(runs, experiment=True, cutoffs=None):
        defaults, _ = mlflow_run()
        cut = cutoffs or defaults
        for r in runs:
            r["data"]["params"] = [
                {"key": f"cutoff.{k}", "value": training._canonical_cutoff(k, v)} for k, v in defaults.items()
            ]
        monkeypatch.setattr(training, "_experiment", lambda: {"experiment_id": "1"} if experiment else None)
        seen = {}

        def fake_mlflow(path, body=None, method=None):
            seen["body"] = body
            return {"runs": runs}

        monkeypatch.setattr(training, "_mlflow", fake_mlflow)
        found = training._already_trained(CODE_HASH, cut)
        return found, seen

    return go


def test_no_experiment_means_train(decide):
    assert decide([], experiment=False)[0] is None


def test_no_runs_means_train(decide):
    found, seen = decide([])
    assert found is None
    assert f"tags.training_code_sha256 = '{CODE_HASH}'" in seen["body"]["filter"]


@pytest.mark.parametrize("status", ["FINISHED", "RUNNING", "FAILED", "KILLED"])
def test_any_recorded_run_of_this_code_skips(decide, status):
    # A failed worker is retried only with force, so a crashing Job is not queued every 30 minutes.
    assert decide([mlflow_run(status)[1]])[0] is not None


def test_different_cutoffs_train(decide, training):
    other = {
        "train_end": "2018-02-28T23:59:59-03:00",
        "validation_end": "2018-04-30T23:59:59-03:00",
        "as_of": "2018-06-29T23:59:59-03:00",
    }
    assert decide([mlflow_run()[1]], cutoffs=other)[0] is None


def build_file(training, monkeypatch, tmp_path, doc):
    path = tmp_path / "promiseops_build.json"
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(training, "BUILD_FILE", path)


def test_missing_hash_fails(training, monkeypatch, tmp_path):
    build_file(training, monkeypatch, tmp_path, {"worker_image": IMAGE, "source_commit": COMMIT})
    with pytest.raises(FailNoRetry, match="training_code_sha256"):
        training._require_code_hash(training._read_build())


def test_hash_read_from_build(training, monkeypatch, tmp_path):
    build_file(training, monkeypatch, tmp_path, {"training_code_sha256": CODE_HASH})
    assert training._require_code_hash(training._read_build()) == CODE_HASH


def test_force_param_is_declared(training):
    import inspect

    src = inspect.getsource(training)
    assert '"force": False' in src and 'schedule="*/30 * * * *"' in src


def test_claim_run_sets_hash_tag(training, monkeypatch):
    tags = []
    monkeypatch.setattr(training, "_mlflow", lambda path, body=None, method=None: tags.append(body))
    run = {"info": {"run_id": "r1"}, "data": {"tags": []}}
    job = {"request_id": "req", "training_code_sha256": CODE_HASH}
    training._claim_run(run, job, "dagrun")
    assert {"run_id": "r1", "key": "training_code_sha256", "value": CODE_HASH} in tags


# --- training: submit error handling ----------------------------------------


REQUEST = {
    "image": IMAGE,
    "source_commit": COMMIT,
    "mode": "train",
    "request_id": "train-x",
    "train_end": "a",
    "validation_end": "b",
    "as_of": "c",
    "since_ms": 1,
    "training_code_sha256": CODE_HASH,
}


@pytest.mark.parametrize("code", [400, 401, 403, 404, 422])
def test_training_4xx_does_not_retry(training, monkeypatch, code):
    monkeypatch.setattr(training, "_gateway", lambda *_a, **_k: (code, b"{}"))
    with pytest.raises(FailNoRetry):
        _submit(training)


def _submit(training):
    # the task body is extracted from the DAG source with ast, so it runs without the TaskFlow decorator
    return training_submit(training)(REQUEST)


def training_submit(training):
    import ast

    src = Path(training.__file__).read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "submit_training_job":
            node.decorator_list = []
            mod = ast.Module(body=[node], type_ignores=[])
            ns = dict(vars(training))
            exec(compile(ast.fix_missing_locations(mod), "submit", "exec"), ns)  # noqa: S102
            return ns["submit_training_job"]
    raise AssertionError("submit_training_job not found")


@pytest.mark.parametrize("code", [429, 500, 503])
def test_training_429_and_5xx_retry(training, monkeypatch, code):
    monkeypatch.setattr(training, "_gateway", lambda *_a, **_k: (code, b"{}"))
    with pytest.raises(RuntimeError) as err:
        _submit(training)
    assert not isinstance(err.value, FailNoRetry)


def test_training_accepts_202(training, monkeypatch):
    monkeypatch.setattr(training, "_gateway", lambda *_a, **_k: (202, b'{"job": "j1"}'))
    out = _submit(training)
    assert out["training_code_sha256"] == CODE_HASH and out["job"]["job"] == "j1"


# --- gateway helpers of both DAGs -------------------------------------------


def _urlopen_raising(exc):
    def fake(*_a, **_k):
        raise exc

    return fake


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("COMPANY_GATEWAY_URL", "http://gw.example")
    monkeypatch.setenv("COMPANY_FEED_KEY", "test-key")


@pytest.mark.parametrize("code", [400, 403, 404])
def test_ingestion_4xx_fails_without_retry(ingestion, monkeypatch, env, code):
    monkeypatch.setattr(ingestion, "urlopen", _urlopen_raising(http_error(code)))
    with pytest.raises(FailNoRetry):
        ingestion._gateway("/feed")


@pytest.mark.parametrize("exc", [http_error(429), http_error(500), http_error(503), URLError("down")])
def test_ingestion_retryable_errors_propagate(ingestion, monkeypatch, env, exc):
    monkeypatch.setattr(ingestion, "urlopen", _urlopen_raising(exc))
    with pytest.raises(type(exc)) as err:
        ingestion._gateway("/feed")
    assert not isinstance(err.value, FailNoRetry)


@pytest.mark.parametrize("code", [400, 404])
def test_training_gateway_helper_still_returns_status(training, monkeypatch, env, code):
    monkeypatch.setattr(training, "urlopen", _urlopen_raising(http_error(code)))
    assert training._gateway("/training", {})[0] == code
