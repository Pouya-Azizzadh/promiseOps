"""Tests for the worker entry point in train mode (monitor-train is covered by test_monitor_worker.py)."""

from __future__ import annotations

import json

import pytest
from test_bundle import CUTOFFS, frame

from promiseops import bundle as b
from promiseops import model as m
from promiseops import worker as w
from promiseops.data import FEATURE_COLUMNS

ARGS = [
    "--train-end",
    "2018-01-31T23:59:59-03:00",
    "--validation-end",
    "2018-04-30T23:59:59-03:00",
    "--as-of",
    "2018-06-29T23:59:59-03:00",
]
DATASET = {"batches": 26, "receipts_sha256": "d" * 64, "as_of": "2018-06-30T02:59:59+00:00"}


@pytest.fixture(scope="module")
def fake_result():
    train, validation = frame(2_000, seed=20), frame(800, seed=21)
    X, y = train[FEATURE_COLUMNS], train["late_label"]
    candidate = m.make_logistic().fit(X, y)
    baseline = m.make_baseline().fit(X, y)
    return {
        "approach": "logistic_regression",
        "model": candidate,
        "baseline": baseline,
        "models": {"baseline": baseline, "logistic_regression": candidate},
        "metrics": {
            "baseline": m.evaluate(
                validation["order_id"], validation["late_label"], m.score(baseline, validation)
            ),
            "logistic_regression": m.evaluate(
                validation["order_id"], validation["late_label"], m.score(candidate, validation)
            ),
        },
        "cutoffs": CUTOFFS,
        "maturity_days": 30,
        "train": m.cohort_summary(train),
        "validation": m.cohort_summary(validation),
        "validation_cohort": validation,
    }


@pytest.fixture
def env(tmp_path, monkeypatch, fake_result):
    monkeypatch.setattr(m, "train_candidate", lambda *a, **k: fake_result)
    monkeypatch.setattr(b, "load_dataset_identity", lambda *a, **k: DATASET)
    return {
        "PROMISEOPS_ARTIFACTS": str(tmp_path / "artifacts"),
        "PROMISEOPS_INCUMBENT": str(tmp_path / "image-release"),
        "CI_COMMIT_SHA": "a" * 40,
    }


def summary(env):
    return json.loads((w._paths(env)[1]).read_text())


def test_first_candidate_is_compared_with_the_baseline(env):
    code = w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)
    result = summary(env)

    assert code == w.EXIT_OK
    assert result["status"] == "completed"
    assert result["champion_version"] == "baseline"
    assert result["decision"] == "accept"
    assert result["source_commit"] == "a" * 40
    release = b.verify_bundle(result["bundle_dir"])
    assert release["model_version"] == result["model_version"]
    assert release["dataset"] == DATASET
    assert release["gate"]["champion_version"] == "baseline"


def test_incumbent_bundle_from_the_image_becomes_champion(env, fake_result):
    incumbent = b.save_bundle(
        env["PROMISEOPS_INCUMBENT"],
        fake_result["baseline"],
        {
            "approach": "baseline",
            "feature_contract_sha256": b.feature_contract_sha256(),
        },
    )
    before = sorted(p.name for p in w._paths(env)[2].iterdir())

    code = w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)

    assert code == w.EXIT_OK
    assert summary(env)["champion_version"] == incumbent["model_version"]
    # The trusted image bundle is copied, never modified in place.
    assert sorted(p.name for p in w._paths(env)[2].iterdir()) == before
    assert (w._paths(env)[0] / "incumbent" / b.RELEASE_FILE).exists()


def test_tampered_incumbent_fails_instead_of_falling_back(env, fake_result):
    b.save_bundle(
        env["PROMISEOPS_INCUMBENT"],
        fake_result["baseline"],
        {
            "approach": "baseline",
            "feature_contract_sha256": b.feature_contract_sha256(),
        },
    )
    with open(w._paths(env)[2] / b.MODEL_FILE, "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(b.BundleIntegrityError):
        w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)


def test_insufficient_cohort_is_reported_not_trained(env, monkeypatch):
    def insufficient(*args, **kwargs):
        raise m.InsufficientCohort("validation cohort is insufficient: n=12, late=0")

    monkeypatch.setattr(m, "train_candidate", insufficient)
    code = w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)

    assert code == w.EXIT_INSUFFICIENT_COHORT
    result = summary(env)
    assert result["status"] == "insufficient_cohort"
    assert "n=12" in result["reason"]
    assert not (w._paths(env)[0] / "candidate").exists()


def test_cutoffs_are_required():
    with pytest.raises(SystemExit):
        w.parse_args(["--mode", "train", "--train-end", "2018-01-31T23:59:59-03:00"])


def test_accepted_candidate_is_logged_and_registered(env, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    env = {**env, "MLFLOW_TRACKING_URI": uri}
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")

    code = w.main(ARGS, engine=object(), env=env)

    assert code == w.EXIT_OK
    info = summary(env)["mlflow"]
    assert info["registered_version"] == "1"
    run = mlflow.MlflowClient(tracking_uri=uri).get_run(info["run_id"])
    assert run.data.tags["source_commit"] == "a" * 40
    assert run.data.tags["champion_version"] == "baseline"


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_plain_postgres_urls_use_the_psycopg_driver(scheme):
    import sys

    from sqlalchemy import create_engine

    url = w.normalize_database_url(f"{scheme}://user:pw@localhost:5432/db?sslmode=disable")
    assert url.drivername == "postgresql+psycopg"
    assert (url.username, url.password, url.host, url.database) == ("user", "pw", "localhost", "db")
    assert url.query == {"sslmode": "disable"}
    assert create_engine(url).dialect.driver == "psycopg"  # would raise if psycopg2 were requested
    assert "psycopg2" not in sys.modules


def test_other_database_drivers_are_left_alone():
    assert w.normalize_database_url("postgresql+psycopg://u@h/db").drivername == "postgresql+psycopg"
    assert w.normalize_database_url("sqlite:///x.db").drivername == "sqlite"


def test_main_builds_the_engine_from_the_normalized_url(env, monkeypatch):
    seen = []
    monkeypatch.setattr(w, "create_engine", lambda url: seen.append(url) or object())
    env = {**env, "PROMISEOPS_DATABASE_URL": "postgresql://u:p@h/db"}
    assert w.main([*ARGS, "--skip-mlflow"], env=env) == w.EXIT_OK
    assert seen[0].drivername == "postgresql+psycopg"


def test_unexpected_error_leaves_a_failed_summary_without_the_message(env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("could not connect: password=hunter2 SELECT secret")

    monkeypatch.setattr(m, "train_candidate", boom)
    with pytest.raises(RuntimeError):
        w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)

    result = summary(env)
    assert result["status"] == "failed"
    assert result["error"] == "RuntimeError"
    assert "hunter2" not in w._paths(env)[1].read_text()


@pytest.mark.parametrize("commit", [None, "", "unknown", "A" * 40, "a" * 39, "g" * 40])
def test_real_runs_require_a_full_lowercase_commit_sha(env, commit):
    env = {key: value for key, value in env.items() if key != "CI_COMMIT_SHA"}
    if commit is not None:
        env["CI_COMMIT_SHA"] = commit

    code = w.main(ARGS, engine=object(), env=env)

    assert code == w.EXIT_INVALID_ENVIRONMENT == 2
    assert summary(env)["status"] == "invalid_environment"
    assert not (w._paths(env)[0] / "candidate").exists()


def test_local_dry_runs_may_leave_the_commit_unknown(env):
    env = {key: value for key, value in env.items() if key != "CI_COMMIT_SHA"}
    assert w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env) == w.EXIT_OK
    assert summary(env)["source_commit"] == "unknown"


def test_release_record_names_the_batch_schema_version(env):
    w.main([*ARGS, "--skip-mlflow"], engine=object(), env=env)
    release = b.verify_bundle(summary(env)["bundle_dir"])
    assert release["batch_schema_version"] == "1.0"
