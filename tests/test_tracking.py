"""MLflow tracking tests. Skipped where MLflow is not installed (CI uses the core lock only)."""

from __future__ import annotations

import pytest

mlflow = pytest.importorskip("mlflow")

from test_bundle import trained  # noqa: F401  (module-scoped fixture)

from promiseops import bundle as b
from promiseops import tracking as t


@pytest.fixture
def tracking_uri(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the local SQLite store keeps artifacts in ./mlruns
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    return f"sqlite:///{tmp_path / 'mlflow.db'}"


@pytest.fixture
def saved_bundle(tmp_path, trained):  # noqa: F811
    model, _, release = trained
    directory = tmp_path / "bundle"
    return directory, b.save_bundle(directory, model, release)


def test_run_persists_exact_bundle_and_release_record(tmp_path, saved_bundle, tracking_uri):
    directory, saved = saved_bundle
    info = t.log_candidate(directory, tracking_uri=tracking_uri)

    run = mlflow.MlflowClient(tracking_uri=tracking_uri).get_run(info["run_id"])
    assert run.data.tags["model_sha256"] == saved["model_sha256"]
    assert run.data.tags["model_version"] == saved["model_version"]
    assert run.data.tags["gate_decision"] == saved["gate"]["decision"]
    assert run.data.tags["validation_cohort_hash"] == saved["validation"]["cohort_hash"]
    assert run.data.params["maturity_days"] == str(saved["maturity_days"])
    assert run.data.metrics["validation.logistic_regression.recall_at_10"] == pytest.approx(
        saved["metrics"]["logistic_regression"]["recall_at_10"]
    )

    downloaded = t.download_bundle(info["run_id"], tmp_path / "download", tracking_uri=tracking_uri)
    assert downloaded == saved


def test_registration_adds_versions_without_promoting(saved_bundle, tracking_uri):
    directory, _ = saved_bundle
    first = t.log_candidate(directory, tracking_uri=tracking_uri)
    second = t.log_candidate(directory, tracking_uri=tracking_uri)
    assert (first["registered_version"], second["registered_version"]) == ("1", "2")

    registered = mlflow.MlflowClient(tracking_uri=tracking_uri).get_registered_model(t.REGISTERED_MODEL)
    assert not registered.aliases


def test_tampered_bundle_is_not_logged(saved_bundle, tracking_uri):
    directory, _ = saved_bundle
    with open(directory / b.MODEL_FILE, "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(b.BundleIntegrityError):
        t.log_candidate(directory, tracking_uri=tracking_uri)


def test_missing_tracking_uri_is_an_error(saved_bundle, monkeypatch):
    directory, _ = saved_bundle
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(RuntimeError):
        t.log_candidate(directory)
