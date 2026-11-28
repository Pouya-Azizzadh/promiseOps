"""Immutable model bundle: the fitted pipeline plus its release record.

A bundle is a directory with two files:

- ``model.joblib``: the fitted scikit-learn pipeline (preprocessing + model).
- ``release.json``: the model record required by the contract (identity, SHA256,
  source commit, software versions, data identity, cutoffs, cohorts, metrics, gate).

The API loads a bundle once at startup and does not need MLflow. ``load_bundle``
refuses to unpickle a model whose SHA256 differs from the release record.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import tempfile
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import joblib
from sqlalchemy import text

from .contracts import Batch, digest, instant
from .data import FEATURE_COLUMNS

SCHEMA_VERSION = "1.0"
BATCH_SCHEMA_VERSION = Batch.model_fields[
    "schema_version"
].default  # DB schema identity with the feature hash
MODEL_FILE = "model.joblib"
RELEASE_FILE = "release.json"
PACKAGES = ("scikit-learn", "numpy", "pandas", "scipy", "joblib", "promiseops-student")


class BundleIntegrityError(RuntimeError):
    """The bundle on disk does not match its release record."""


def file_sha256(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def feature_contract_sha256():
    return digest(FEATURE_COLUMNS)


def software_versions():
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def dataset_identity_from_receipts(receipts):
    """Order-independent identity of the ingested batches: [(batch_id, payload_sha256), ...]."""
    pairs = sorted([str(batch_id), str(sha).strip()] for batch_id, sha in receipts)
    return {"batches": len(pairs), "receipts_sha256": digest(pairs)}


_RECEIPTS = text("""
    SELECT batch_id, payload_sha256
    FROM ingestion_receipts
    WHERE available_at <= :as_of
""")


def load_dataset_identity(connection, *, as_of):
    engine = getattr(connection, "engine", connection)
    with engine.connect() as conn:
        rows = conn.execute(_RECEIPTS, {"as_of": instant(as_of)}).all()
    return {**dataset_identity_from_receipts(rows), "as_of": instant(as_of).isoformat()}


def build_release(result, decision, *, source_commit, dataset, champion_version):
    """Release record for a trained candidate (model SHA256 is added by save_bundle)."""
    cutoffs = result["cutoffs"]
    return {
        "schema_version": SCHEMA_VERSION,
        "approach": result["approach"],
        "source_commit": source_commit,
        "created_at": datetime.now(UTC).isoformat(),
        "software": software_versions(),
        "features": list(FEATURE_COLUMNS),
        "feature_contract_sha256": feature_contract_sha256(),
        "batch_schema_version": BATCH_SCHEMA_VERSION,
        "dataset": dataset,
        "cutoffs": cutoffs,
        "label_cutoff": {"train": cutoffs["train_end"], "evaluation": cutoffs["as_of"]},
        "maturity_days": result["maturity_days"],
        "train": result["train"],
        "validation": result["validation"],
        "metrics": result["metrics"],
        "gate": {
            "decision": decision["decision"],
            "gates": decision["gates"],
            "thresholds": decision["thresholds"],
            "champion_version": champion_version,
            "candidate": decision["candidate"],
            "champion": decision["champion"],
            "cohort_hash": decision["cohort_hash"],
        },
    }


def _write_atomic(path, data):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def save_bundle(directory, model, release):
    """Write model + release record; returns the completed release record."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILE

    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{MODEL_FILE}.")
    os.close(fd)
    try:
        joblib.dump(model, tmp)
        os.replace(tmp, model_path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise

    sha = file_sha256(model_path)
    release = {
        **release,
        "model_sha256": sha,
        "model_version": f"{release['approach']}-{sha[:12]}",
    }
    _write_atomic(directory / RELEASE_FILE, json.dumps(release, indent=2, sort_keys=True).encode())
    return release


def read_release(directory):
    return json.loads((Path(directory) / RELEASE_FILE).read_text())


def verify_bundle(directory):
    """Check the model file hash and feature contract without unpickling the model."""
    directory = Path(directory)
    release = read_release(directory)
    actual = file_sha256(directory / MODEL_FILE)
    if actual != release.get("model_sha256"):
        raise BundleIntegrityError(
            f"model SHA256 mismatch: release={release.get('model_sha256')} actual={actual}"
        )
    if release.get("feature_contract_sha256") != feature_contract_sha256():
        raise BundleIntegrityError("bundle was trained on a different feature contract")
    return release


def load_bundle(directory):
    """Verify, then load the fitted pipeline. Returns (model, release)."""
    release = verify_bundle(directory)
    model = joblib.load(Path(directory) / MODEL_FILE)
    return model, release
