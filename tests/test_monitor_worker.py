"""`--mode monitor-train` on synthetic orders in PostgreSQL: report first, fit only when recommended."""

from __future__ import annotations

import json
import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from dummy_bundle import write_dummy_bundle
from sqlalchemy import create_engine, insert, text

sys.path.insert(0, str(Path(__file__).parent / "model_review"))
from model_review_helpers import ROOT, URL, build, synth

from promiseops import bundle as b
from promiseops import monitor, tracking
from promiseops import worker as w
from promiseops.api import store
from promiseops.data import build_features

pytestmark = pytest.mark.skipif(not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL tests")

ARGS = [
    "--mode",
    "monitor-train",
    "--train-end",
    "2017-04-30T23:59:59-03:00",
    "--validation-end",
    "2017-05-31T23:59:59-03:00",
    "--as-of",
    "2017-06-29T23:59:59-03:00",
    "--skip-mlflow",
]
MONITOR_AS_OF = datetime(2017, 6, 30, 2, 59, 59, tzinfo=UTC)


@pytest.fixture(scope="module")
def engine():
    admin = create_engine(URL)
    schema = "mon_" + uuid.uuid4().hex[:10]
    with admin.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
    eng = create_engine(URL, connect_args={"options": f"-csearch_path={schema}"})
    ddl = (ROOT / "sql/001_initial_schema.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", "")
    try:
        with eng.begin() as c:
            for statement in ddl.split(";"):
                if statement.strip():
                    c.exec_driver_sql(statement)
        build(eng, synth(3000))
        yield eng
    finally:
        eng.dispose()
        with admin.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


def seed_predictions(engine, risk_of_label):
    """Two scores (retry) for every order approved 2017-05-01..2017-06-15; risk comes from the label."""
    with engine.begin() as conn:
        store.predictions.metadata.create_all(conn)
        conn.execute(text("DELETE FROM predictions"))
        ids = [
            r[0]
            for r in conn.execute(
                text(
                    "SELECT order_id FROM orders WHERE approved_at >= '2017-05-01' AND approved_at < '2017-06-15'"
                )
            )
        ]
    labels = build_features(engine, ids, as_of=MONITOR_AS_OF.isoformat(), labeled=True).set_index("order_id")
    rng = np.random.default_rng(3)
    rows = []
    for order_id in ids:
        for attempt in range(2):
            label = labels["late_label"].get(order_id, 0)
            rows.append(
                {
                    "request_id": f"{order_id}-{attempt}",
                    "order_id": order_id,
                    "response_json": "{}",
                    "model_version": "dummy",
                    "model_sha256": "0" * 64,
                    "risk_probability": float(risk_of_label(label, rng)),
                    "as_of": datetime(2017, 6, 16, tzinfo=UTC) + timedelta(hours=attempt),
                    "source": "api",
                }
            )
    with engine.begin() as conn:
        conn.execute(insert(store.predictions), rows)
    return len(ids)


def good_risk(label, rng):
    return 0.3 * label + rng.uniform(0, 0.2)


def bad_risk(label, rng):
    return 0.3 * (1 - label) + rng.uniform(0, 0.2)  # ranks the late orders last


@pytest.fixture
def env(tmp_path, engine):
    incumbent = tmp_path / "image-release"
    write_dummy_bundle(incumbent, prevalence=0.15)
    release = json.loads((incumbent / b.RELEASE_FILE).read_text())
    release["cutoffs"] = {
        "train_end": "2017-04-30T23:59:59-03:00",
        "validation_end": "2017-05-31T23:59:59-03:00",
        "as_of": "2017-06-29T23:59:59-03:00",
    }
    release["gate"] = {"candidate": {"recall_at_10": 0.5, "pr_auc": 0.5, "brier": 0.2}}
    (incumbent / b.RELEASE_FILE).write_text(json.dumps(release))
    return {"PROMISEOPS_ARTIFACTS": str(tmp_path / "artifacts"), "PROMISEOPS_INCUMBENT": str(incumbent)}


def summary(env):
    return json.loads(w._paths(env)[1].read_text())


def report(env):
    return json.loads((w._paths(env)[0] / "report.json").read_text())


def test_healthy_model_persists_report_and_does_not_train(engine, env):
    seeded = seed_predictions(engine, good_risk)
    code = w.main(ARGS, engine=engine, env=env)
    result, rep = summary(env), report(env)

    assert code == w.EXIT_OK and result["status"] == "no_retrain"
    assert rep["retrain_recommended"] is False and rep["reasons"] == []
    assert rep["labels"]["predicted_orders"] == seeded  # two scores per order count once
    assert 100 < rep["labels"]["unique_mature_orders"] <= seeded
    assert rep["labels"]["metrics"]["recall_at_10"] > 0.5
    assert [win["unique_orders"] >= 100 for win in rep["drift"]["windows"]] == [True, True]
    assert rep["drift"]["persistent"] == []
    assert not (w._paths(env)[0] / "candidate").exists()  # no fit


def test_degraded_model_recommends_and_retrains(engine, env):
    seed_predictions(engine, bad_risk)
    code = w.main(ARGS, engine=engine, env=env)
    result, rep = summary(env), report(env)

    assert code == w.EXIT_OK and result["status"] == "retrained"
    assert rep["retrain_recommended"] is True
    assert any("below the 0.10 random-review baseline" in reason for reason in rep["reasons"])
    assert result["reasons"] == rep["reasons"]
    assert result["decision"] in ("accept", "reject") and result["training"]["status"] == "completed"
    release = b.verify_bundle(result["training"]["bundle_dir"])
    assert release["gate"]["champion_version"] == result["training"]["champion_version"]


def test_no_incumbent_reports_no_reference_and_recommends_nothing(engine, env):
    code = w.main(ARGS, engine=engine, env={**env, "PROMISEOPS_INCUMBENT": "/nonexistent"})
    assert code == w.EXIT_OK
    assert summary(env)["status"] == "no_retrain"
    assert report(env)["status"] == "no_reference" and report(env)["retrain_recommended"] is False


def test_forced_recommendation_with_insufficient_cohort_exits_3(engine, env, monkeypatch):
    real = monitor.build_report

    def forced(*args, **kwargs):
        return {**real(*args, **kwargs), "retrain_recommended": True, "reasons": ["forced"]}

    monkeypatch.setattr(monitor, "build_report", forced)
    args = [*ARGS]
    args[args.index("--train-end") + 1] = "2017-02-10T23:59:59-03:00"  # leaves no mature training orders
    args[args.index("--validation-end") + 1] = "2017-02-20T23:59:59-03:00"
    args[args.index("--as-of") + 1] = "2017-03-01T00:00:00-03:00"
    code = w.main(args, engine=engine, env=env)
    assert code == w.EXIT_INSUFFICIENT_COHORT
    assert summary(env)["status"] == "insufficient_cohort" and summary(env)["reasons"] == ["forced"]
    assert report(env)["reasons"] == ["forced"]  # the report was persisted before the fit


def test_invalid_environment_without_commit(engine, env):
    args = [a for a in ARGS if a != "--skip-mlflow"]
    assert w.main(args, engine=engine, env=env) == w.EXIT_INVALID_ENVIRONMENT


def test_monitoring_report_is_logged_as_its_own_run(engine, env, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    seed_predictions(engine, good_risk)
    args = [a for a in ARGS if a != "--skip-mlflow"]
    code = w.main(args, engine=engine, env={**env, "CI_COMMIT_SHA": "c" * 40, "MLFLOW_TRACKING_URI": uri})

    assert code == w.EXIT_OK
    run = mlflow.get_run(summary(env)["mlflow"]["run_id"])
    assert run.data.tags["mode"] == "monitor" and run.data.tags["retrain_recommended"] == "false"
    assert run.data.tags["source_commit"] == "c" * 40
    assert run.data.tags["retrain_status"] == "not_recommended"
    assert run.data.params["as_of"] == report(env)["as_of"]
    assert run.data.metrics["labels.recall_at_10"] > 0.5
    assert any(key.startswith("drift.latest.") for key in run.data.metrics)
    assert "report.json" in [a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id)]
    assert experiment_name(run) == tracking.EXPERIMENT


def experiment_name(run):
    import mlflow

    return mlflow.get_experiment(run.info.experiment_id).name
