"""Persist candidate runs and their exact bundles to MLflow.

MLflow is installed only in the worker image (requirements-tracking.lock), so it is
imported lazily. Registration creates a new model version and never sets an alias:
registering a candidate does not promote it to production.
"""

from __future__ import annotations

import os
from pathlib import Path

from .bundle import verify_bundle

EXPERIMENT = "promiseops-late-delivery"
REGISTERED_MODEL = "promiseops-late-delivery"
BUNDLE_ARTIFACT_PATH = "bundle"


def _numeric(metrics):
    return {
        key: float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def run_params(release):
    params = {f"cutoff.{key}": value for key, value in release["cutoffs"].items()}
    params.update(
        {
            "approach": release["approach"],
            "maturity_days": release["maturity_days"],
            "train.n": release["train"]["n"],
            "train.prevalence": round(release["train"]["prevalence"], 6),
            "validation.n": release["validation"]["n"],
            "validation.prevalence": round(release["validation"]["prevalence"], 6),
            "dataset.batches": release["dataset"]["batches"],
        }
    )
    params.update({f"software.{key}": value for key, value in release["software"].items()})
    return params


def run_tags(release):
    return {
        "model_version": release["model_version"],
        "model_sha256": release["model_sha256"],
        "source_commit": release["source_commit"],
        "approach": release["approach"],
        "gate_decision": release["gate"]["decision"],
        "champion_version": str(release["gate"]["champion_version"]),
        "validation_cohort_hash": release["validation"]["cohort_hash"],
        "train_cohort_hash": release["train"]["cohort_hash"],
        "dataset_receipts_sha256": release["dataset"]["receipts_sha256"],
        "feature_contract_sha256": release["feature_contract_sha256"],
    }


def run_metrics(release):
    metrics = {}
    for name, values in release["metrics"].items():
        for key, value in _numeric(values).items():
            metrics[f"validation.{name}.{key}"] = value
    for side in ("candidate", "champion"):
        for key, value in _numeric(release["gate"][side]).items():
            metrics[f"gate.{side}.{key}"] = value
    return metrics


def _ensure_registered_model(client, name):
    from mlflow.exceptions import MlflowException

    try:
        client.get_registered_model(name)
    except MlflowException:
        client.create_registered_model(name, description="PromiseOps late-delivery risk at order approval.")


def log_candidate(
    bundle_dir, *, tracking_uri=None, experiment=EXPERIMENT, registered_model=REGISTERED_MODEL, register=True
):
    """Verify a saved bundle, then log it with its release record as one MLflow run."""
    import mlflow
    from mlflow import MlflowClient

    release = verify_bundle(bundle_dir)
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not set")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=release["model_version"]) as run:
        mlflow.set_tags(run_tags(release))
        mlflow.log_params(run_params(release))
        mlflow.log_metrics(run_metrics(release))
        mlflow.log_artifacts(str(bundle_dir), artifact_path=BUNDLE_ARTIFACT_PATH)
        run_id = run.info.run_id

    registered_version = None
    if register:
        client = MlflowClient(tracking_uri=uri)
        _ensure_registered_model(client, registered_model)
        version = client.create_model_version(
            name=registered_model,
            source=f"runs:/{run_id}/{BUNDLE_ARTIFACT_PATH}",
            run_id=run_id,
            tags={
                "model_version": release["model_version"],
                "model_sha256": release["model_sha256"],
                "gate_decision": release["gate"]["decision"],
            },
            description=f"Candidate {release['model_version']} (not promoted).",
        )
        registered_version = str(version.version)

    return {
        "tracking_uri": uri,
        "experiment": experiment,
        "run_id": run_id,
        "registered_model": registered_model if register else None,
        "registered_version": registered_version,
        "model_version": release["model_version"],
    }


def download_bundle(run_id, destination, *, tracking_uri=None):
    """Fetch a logged bundle and verify it; returns the release record."""
    import mlflow

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=BUNDLE_ARTIFACT_PATH, dst_path=str(destination)
    )
    return verify_bundle(local)


def monitoring_metrics(report):
    """Flat numeric metrics of a monitoring report: drift values per window and label metrics."""
    metrics = {}
    drift, labels = report.get("drift"), report.get("labels")
    if drift:
        for name, entry in drift["features"].items():
            for window, value in entry["values"].items():
                if value is not None:
                    metrics[f"drift.{window}.{name}"] = float(value)
        metrics["drift.persistent_features"] = float(len(drift["persistent"]))
        for window in drift["windows"]:
            metrics[f"drift.{window['name']}.unique_orders"] = float(window["unique_orders"])
    if labels:
        metrics["labels.unique_mature_orders"] = float(labels["unique_mature_orders"])
        metrics["labels.positives"] = float(labels["positives"])
        for key, value in _numeric(labels.get("metrics") or {}).items():
            metrics[f"labels.{key}"] = value
        for key, value in (labels.get("deltas") or {}).items():
            metrics[f"labels.delta.{key}"] = float(value)
    metrics["reasons.count"] = float(len(report.get("reasons", [])))
    return metrics


def log_monitoring_report(
    report_path, report, *, source_commit, retrain_status, tracking_uri=None, experiment=EXPERIMENT
):
    """Log a monitoring report as its own run (tag mode=monitor) in the model experiment."""
    import mlflow

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is not set")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"monitor-{report['as_of']}") as run:
        mlflow.set_tags(
            {
                "mode": "monitor",
                "retrain_recommended": str(bool(report["retrain_recommended"])).lower(),
                "retrain_status": retrain_status,
                "source_commit": source_commit,
                "report_status": report["status"],
                "reasons": " | ".join(report.get("reasons", []))[:4000],
                "model_version": str(report.get("model_version")),
            }
        )
        mlflow.log_param("as_of", report["as_of"])
        mlflow.log_metrics(monitoring_metrics(report))
        mlflow.log_artifact(str(report_path))
        run_id = run.info.run_id
    return {"tracking_uri": uri, "experiment": experiment, "run_id": run_id}


def set_run_tags(run_id, tags, *, tracking_uri=None):
    """Update tags on an existing run (the monitor run learns its retraining outcome after the fit)."""
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri or os.environ.get("MLFLOW_TRACKING_URI"))
    for key, value in tags.items():
        client.set_tag(run_id, key, value)
