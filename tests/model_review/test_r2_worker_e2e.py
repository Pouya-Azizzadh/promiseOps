"""End-to-end check of `python -m promiseops.worker` on synthetic orders; all output goes under tmp_path."""

import json
import os
import shutil
import subprocess
import sys
import uuid

import joblib
import pytest
from model_review_helpers import ROOT, URL, build, synth
from sqlalchemy import create_engine, text

from promiseops import bundle
from promiseops.data import FEATURE_COLUMNS, build_features

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)

ARGS = [
    "--train-end",
    "2017-04-30T23:59:59-03:00",
    "--validation-end",
    "2017-05-31T23:59:59-03:00",
    "--as-of",
    "2017-07-31T23:59:59-03:00",
    "--skip-mlflow",
]
AS_OF = "2017-07-31T23:59:59-03:00"


@pytest.fixture(scope="module")
def worker_env(tmp_path_factory):
    admin = create_engine(URL)
    schema = "review_r2_" + uuid.uuid4().hex[:8]
    with admin.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
    eng = create_engine(URL, connect_args={"options": f"-csearch_path={schema}"})
    ddl = (ROOT / "sql/001_initial_schema.sql").read_text().replace("BEGIN;", "").replace("COMMIT;", "")
    tmp = tmp_path_factory.mktemp("r2_worker")
    try:
        with eng.begin() as c:
            for st in ddl.split(";"):
                if st.strip():
                    c.exec_driver_sql(st)
        build(eng, synth(1200))
        sep = "&" if "?" in URL else "?"
        dburl = URL + sep + f"options=-csearch_path%3D{schema}"
        env = dict(os.environ, PROMISEOPS_DATABASE_URL=dburl, PROMISEOPS_INCUMBENT=str(tmp / "nonexist"))
        # A developer shell may export .env; the worker must only see this test's paths.
        for name in ("CI_COMMIT_SHA", "PROMISEOPS_RELEASE", "PROMISEOPS_ARTIFACTS", "MLFLOW_TRACKING_URI"):
            env.pop(name, None)
        yield eng, env, tmp
    finally:
        eng.dispose()
        with admin.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()


def run(worker_env, name, extra_env=None, mode="train", args=None):
    _, env, tmp = worker_env
    e = dict(env, PROMISEOPS_ARTIFACTS=str(tmp / name), **(extra_env or {}))
    p = subprocess.run(
        [sys.executable, "-m", "promiseops.worker", "--mode", mode, *(args or ARGS)],
        env=e,
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    return p, tmp / name


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def run1(worker_env):
    p, art = run(worker_env, "run1")
    assert p.returncode in (0, 3), p.stderr[-1500:]
    return art


def test_candidate_record_and_summary(run1):
    rel = read(run1 / "candidate/release.json")
    assert rel["model_version"] == f"{rel['approach']}-{rel['model_sha256'][:12]}"
    assert rel["source_commit"] == "unknown"  # M-S3: silent default when CI_COMMIT_SHA is unset
    assert rel["gate"]["champion"] == rel["metrics"]["baseline"]  # first candidate vs prior-only baseline
    summary = read(run1 / "release.json")
    assert summary["decision"] and summary["gates"]


def test_same_data_same_model(worker_env, run1):
    p, art2 = run(worker_env, "run2")
    assert p.returncode in (0, 3), p.stderr[-1500:]
    a, b = read(run1 / "candidate/release.json"), read(art2 / "candidate/release.json")
    assert a["model_sha256"] == b["model_sha256"]
    assert a["metrics"] == b["metrics"]


def test_source_commit_from_env(worker_env):
    p, art = run(worker_env, "run3", {"CI_COMMIT_SHA": "a" * 40})
    assert p.returncode in (0, 3), p.stderr[-1500:]
    assert read(art / "candidate/release.json")["source_commit"] == "a" * 40


def test_insufficient_cohort_writes_summary(worker_env):
    args = [
        "--train-end",
        "2017-02-10T23:59:59-03:00",
        "--validation-end",
        "2017-02-20T23:59:59-03:00",
        "--as-of",
        "2017-03-01T00:00:00-03:00",
        "--skip-mlflow",
    ]
    _, art = run(worker_env, "insuff", args=args)
    assert (art / "release.json").exists()


def test_loaded_bundle_scores_and_survives_unseen_values(worker_env, run1):
    eng = worker_env[0]
    model, rel = bundle.load_bundle(run1 / "candidate")
    with eng.connect() as c:
        ids = [r[0] for r in c.execute(text("SELECT order_id FROM orders ORDER BY order_id LIMIT 1"))]
    x = build_features(eng, ids, as_of=AS_OF)[FEATURE_COLUMNS]
    pr = model.predict_proba(x)[:, 1]
    assert ((pr >= 0) & (pr <= 1)).all()
    x2 = x.copy()
    x2["primary_category"] = "zzz_new"
    x2["customer_state"] = "XX"
    x2["total_price"] = float("nan")
    assert model.predict_proba(x2).shape == (1, 2)
    assert rel["model_version"].startswith(rel["approach"])


def test_tampered_bundle_refused_before_unpickling(worker_env, run1, tmp_path):
    t = tmp_path / "tamper"
    shutil.copytree(run1 / "candidate", t)
    with open(t / "model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(Exception):  # noqa: B017
        bundle.load_bundle(t)

    marker = tmp_path / "pwned"

    class Evil:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    evil = tmp_path / "evil"
    shutil.copytree(run1 / "candidate", evil)
    joblib.dump(Evil(), evil / "model.joblib")
    with pytest.raises(Exception):  # noqa: B017
        bundle.load_bundle(evil)
    assert not marker.exists()


def test_wrong_feature_contract_hash_refused(run1, tmp_path):
    t = tmp_path / "fc"
    shutil.copytree(run1 / "candidate", t)
    rel = read(t / "release.json")
    rel["feature_contract_sha256"] = "0" * 64
    (t / "release.json").write_text(json.dumps(rel))
    with pytest.raises(Exception):  # noqa: B017
        bundle.load_bundle(t)
