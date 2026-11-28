"""End-to-end test run labelled "test": ingest the feed, queue training through the gateway, tag the result in MLflow."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from airflow.sdk import dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

DAG_DIR = Path(__file__).resolve().parent
BUILD_FILE = DAG_DIR / "promiseops_build.json"
ZIP_NAME = "promiseops.zip"
EXPERIMENT = "promiseops-late-delivery"
TEST_TAG = ("e2e", "test")
SKEW_MS = 2 * 60 * 1000  # Airflow and the worker pod read different clocks
DEFAULT_CUTOFFS = {
    "train_end": "2018-01-31T23:59:59-03:00",
    "validation_end": "2018-04-30T23:59:59-03:00",
    "as_of": "2018-06-29T23:59:59-03:00",
}


def _use_team_code() -> Path | None:
    roots = [Path(p) for p in sys.path if p] + [DAG_DIR] + [d for d in DAG_DIR.parent.iterdir() if d.is_dir()]
    found = next((r / ZIP_NAME for r in roots if (r / ZIP_NAME).is_file()), None)
    if found and str(found) not in sys.path:
        sys.path.insert(0, str(found))
    return found


def _apply_schema(engine, zip_path: Path) -> int:
    """Run the idempotent DDL shipped in the zip (sql/*.sql, in name order) in one transaction; return the statement count.

    Statements are split on ";", which is enough for plain CREATE ... IF NOT EXISTS (no function bodies).
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith("sql/") and n.endswith(".sql"))
        ddl = "\n".join(zf.read(n).decode("utf-8") for n in names)
    if not names:
        raise RuntimeError(f"no sql/*.sql in {zip_path.name}")
    statements = [s.strip() for s in ddl.replace("BEGIN;", "").replace("COMMIT;", "").split(";") if s.strip()]
    with engine.begin() as conn:
        for statement in statements:
            conn.exec_driver_sql(statement)
    return len(statements)


def _gateway(path: str, body: dict | None = None) -> tuple[int, bytes]:
    url = os.environ["COMPANY_GATEWAY_URL"].rstrip("/") + path
    headers = {
        "Authorization": f"Bearer {os.environ['COMPANY_FEED_KEY']}",
        "Content-Type": "application/json",
    }
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(
        Request(url, data=data, headers=headers, method="POST" if data else "GET"), timeout=120
    ) as resp:
        return resp.status, resp.read()


def _feed_path(as_of: str) -> str:
    return "/feed?" + urlencode({"as_of": as_of}) if as_of else "/feed"


def _feed_entries(document) -> list[dict]:
    if isinstance(document, list):
        return document
    for key in ("entries", "releases", "files", "batches"):
        if isinstance(document.get(key), list):
            return document[key]
    raise ValueError(f"unexpected /feed shape, keys: {sorted(document)}")


def _mlflow_base() -> str | None:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    parts = urlsplit(uri)
    return f"{parts.scheme}://{parts.netloc}" if parts.scheme in ("http", "https") else None


def _mlflow(path: str, body: dict | None = None, method: str | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = Request(
        f"{_mlflow_base()}/api/2.0/mlflow/{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method=method or ("POST" if data else "GET"),
    )
    with urlopen(request, timeout=30) as resp:
        return json.loads(resp.read() or b"{}")


def _experiment() -> dict | None:
    """The experiment, or None before the worker's first run creates it (MLflow answers 404)."""
    try:
        return _mlflow(f"experiments/get-by-name?experiment_name={EXPERIMENT}").get("experiment")
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _since_ms(dag_run) -> int:
    """Lower bound for the worker run's start: this DagRun's start minus clock skew; the same on every retry."""
    started = dag_run.start_date or dag_run.run_after
    return int(started.timestamp() * 1000) - SKEW_MS


def _tags(run: dict) -> dict[str, str]:
    return {t["key"]: t["value"] for t in run["data"].get("tags", [])}


def _pick_run(runs: list[dict], airflow_run: str) -> dict | None:
    """Newest run not already claimed by another DagRun (label sets airflow_run_id)."""
    return next((r for r in runs if _tags(r).get("airflow_run_id", airflow_run) == airflow_run), None)


def _readiness(run: dict | None, versions: list[dict]) -> tuple[bool, str]:
    """Whether label can run: the run finished, and an accepted candidate is registered (the worker registers after the run closes)."""
    if run is None:
        return False, "no run of this commit yet"
    status, gate = run["info"]["status"], _tags(run).get("gate_decision")
    if status in ("FAILED", "KILLED"):
        raise AirflowFailException(f"worker run {run['info']['run_id']} ended {status}")
    if status != "FINISHED":
        return False, f"run {run['info']['run_id']} is {status}"
    if gate == "accept" and not versions:
        return False, "candidate accepted, model version not registered yet"
    return True, f"run {run['info']['run_id']} finished, gate {gate}, {len(versions)} version(s)"


def _find(job: dict, airflow_run: str) -> tuple[dict | None, list[dict]]:
    experiment = _experiment()
    if not experiment:
        return None, []
    runs = _mlflow(
        "runs/search",
        {
            "experiment_ids": [experiment["experiment_id"]],
            "filter": f"tags.source_commit = '{job['source_commit']}' and attributes.start_time >= {job['since_ms']}",
            "max_results": 20,
            "order_by": ["attributes.start_time DESC"],
        },
    ).get("runs", [])
    run = _pick_run(runs, airflow_run)
    if run is None:
        return None, []
    search = "model-versions/search?" + urlencode(
        {"filter": f"run_id = '{run['info']['run_id']}'"}
    )  # GET only
    return run, _mlflow(search).get("model_versions", [])


@dag(
    dag_id="promiseops_e2e_test",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["promiseops", "e2e", "test"],
    # Defaults; a trigger's conf overrides them. feed_as_of empty = the whole feed.
    params={**DEFAULT_CUTOFFS, "ingest": True, "feed_as_of": ""},
)
def promiseops_e2e_test():
    @task(retries=2)
    def ingest() -> dict:
        params = get_current_context()["params"]
        if not params.get("ingest", True):
            return {"skipped": True}
        zip_path = _use_team_code()
        if zip_path is None:
            raise RuntimeError(f"{ZIP_NAME} not found next to the DAG or on sys.path")
        from sqlalchemy import create_engine

        from promiseops.contracts import digest
        from promiseops.data import BatchRejected, ingest_batch
        from promiseops.db import normalize_database_url

        _, listing = _gateway(_feed_path(params.get("feed_as_of") or ""))
        document = json.loads(listing)
        feed_as_of = document.get("as_of") if isinstance(document, dict) else None
        entries = sorted(
            _feed_entries(document), key=lambda e: (e["available_at"], e["kind"] != "orders", e["file"])
        )
        engine = create_engine(
            normalize_database_url(os.environ["PROMISEOPS_DATABASE_URL"]), pool_pre_ping=True
        )
        summary = {"feed_as_of": feed_as_of, "batches": 0}
        try:
            summary["schema_statements"] = _apply_schema(engine, zip_path)
            for entry in entries:
                _, raw = _gateway("/feed/" + entry["file"])
                if entry.get("file_sha256") and hashlib.sha256(raw).hexdigest() != entry["file_sha256"]:
                    raise ValueError(f"file_sha256 mismatch: {entry['file']}")
                if digest(json.loads(raw)) != entry["payload_sha256"]:
                    raise ValueError(f"payload_sha256 mismatch: {entry['file']}")
                try:  # raw bytes, so a rejected batch is quarantined exactly as downloaded
                    ingest_batch(
                        engine,
                        raw,
                        as_of=feed_as_of or entry["available_at"],
                        expected_sha256=entry["payload_sha256"],
                    )
                except BatchRejected as exc:  # bad data: retrying would only quarantine it again
                    raise AirflowFailException(f"batch rejected: {entry['file']}: {exc.reason}") from None
                summary["batches"] += 1
        finally:
            engine.dispose()
        print("ingest summary", json.dumps(summary))
        return summary

    @task(retries=2)
    def submit() -> dict:
        context = get_current_context()
        build = json.loads(BUILD_FILE.read_text())
        cutoffs = {key: context["params"][key] for key in DEFAULT_CUTOFFS}
        # Same DagRun, same request_id: a retried POST does not queue a second Job.
        request_id = "test-" + hashlib.sha256(context["dag_run"].run_id.encode()).hexdigest()[:24]
        body = {
            "image": build["worker_image"],
            "source_commit": build["source_commit"],
            "mode": "train",
            "request_id": request_id,
            **cutoffs,
        }
        status, raw = _gateway("/training", body)
        response = json.loads(raw or b"{}")
        print("POST /training ->", status, json.dumps(response), "| request_id", request_id)
        print(
            "image",
            build["worker_image"],
            "| commit",
            build["source_commit"],
            "| cutoffs",
            json.dumps(cutoffs),
        )
        if status != 202:
            raise RuntimeError(f"gateway returned {status}")
        return {
            "request_id": request_id,
            "source_commit": build["source_commit"],
            "since_ms": _since_ms(context["dag_run"]),
            "job": response,
        }

    @task.sensor(poke_interval=60, timeout=3 * 60 * 60, mode="reschedule")
    def wait_for_mlflow_run(job: dict) -> bool:
        """There is no Job status endpoint: wait until the worker's MLflow run is finished (and registered if accepted)."""
        if not _mlflow_base():
            raise RuntimeError(
                "MLFLOW_TRACKING_URI is not available in Airflow; check the run in the MLflow UI"
            )
        ready, reason = _readiness(*_find(job, get_current_context()["dag_run"].run_id))
        print(reason, "| gateway job", job["job"].get("job"), "| request_id", job["request_id"])
        return ready

    @task
    def label(job: dict) -> dict:
        airflow_run = get_current_context()["dag_run"].run_id
        run, versions = _find(job, airflow_run)
        ready, reason = _readiness(run, versions)
        if not ready:
            raise RuntimeError(reason)
        run_id = run["info"]["run_id"]
        for key, value in (
            TEST_TAG,
            ("airflow_dag", "promiseops_e2e_test"),
            ("airflow_run_id", airflow_run),
            ("gateway_request_id", job["request_id"]),
        ):
            _mlflow("runs/set-tag", {"run_id": run_id, "key": key, "value": value})
        for version in versions:
            _mlflow(
                "model-versions/set-tag",
                {
                    "name": version["name"],
                    "version": version["version"],
                    "key": TEST_TAG[0],
                    "value": TEST_TAG[1],
                },
            )
            _mlflow(
                "model-versions/update",
                {
                    "name": version["name"],
                    "version": version["version"],
                    "description": f"e2e test run {airflow_run}; not for release",
                },
                "PATCH",
            )
        tagged, _ = _find(job, airflow_run)
        if tagged is None or _tags(tagged).get(TEST_TAG[0]) != TEST_TAG[1]:
            raise RuntimeError(f"run {run_id} did not keep the {TEST_TAG[0]}={TEST_TAG[1]} tag")
        tags = _tags(run)
        result = {
            "run_id": run_id,
            "model_version": tags.get("model_version"),
            "gate": tags.get("gate_decision"),
            "registered": [f"{v['name']} v{v['version']}" for v in versions],
            "labelled": "=".join(TEST_TAG),
        }
        print("MLflow:", json.dumps(result))
        return result

    job = submit()
    ingest() >> job
    wait_for_mlflow_run(job) >> label(job)


promiseops_e2e_test()
