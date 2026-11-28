"""Daily monitoring: queue `monitor-train` through the gateway and report what the worker decided.

The worker persists a report to MLflow (run tagged mode=monitor) and fits a candidate only when retraining is
recommended. Nothing here promotes or deploys a model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from airflow.sdk import dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

DAG_DIR = Path(__file__).resolve().parent
BUILD_FILE = DAG_DIR / "promiseops_build.json"
EXPERIMENT = "promiseops-late-delivery"
SKEW_MS = 2 * 60 * 1000  # Airflow and the worker pod read different clocks
DEFAULT_CUTOFFS = {
    "train_end": "2018-01-31T23:59:59-03:00",
    "validation_end": "2018-04-30T23:59:59-03:00",
    "as_of": "2018-06-29T23:59:59-03:00",
}
# A failed or killed run does not count: the next daily run retries it.
MONITORED_STATUSES = ("RUNNING", "FINISHED")
SENSOR_TIMEOUT_S = 3 * 60 * 60
# A run still RUNNING after the sensor would have given up is a worker that died without closing it: it no longer counts.
STALE_RUNNING_MS = SENSOR_TIMEOUT_S * 1000 + SKEW_MS
MODEL_VERSION_RE = re.compile(r"[a-z_]+-[0-9a-f]{12}")  # as ci/airflow_sync.py writes it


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


def _find(job: dict) -> dict | None:
    """Newest monitor run of this commit started after the DagRun began."""
    experiment = _experiment()
    if not experiment:
        return None
    runs = _mlflow(
        "runs/search",
        {
            "experiment_ids": [experiment["experiment_id"]],
            "filter": (
                f"tags.mode = 'monitor' and tags.source_commit = '{job['source_commit']}' "
                f"and attributes.start_time >= {job['since_ms']}"
            ),
            "max_results": 5,
            "order_by": ["attributes.start_time DESC"],
        },
    ).get("runs", [])
    return runs[0] if runs else None


def _params(run: dict) -> dict[str, str]:
    return {item["key"]: item["value"] for item in run["data"].get("params", [])}


def _canonical_as_of(value: str) -> str:
    """The UTC ISO form the worker logs as param as_of (contracts.instant)."""
    parsed = datetime.fromisoformat(str(value).strip())
    if parsed.tzinfo is None:
        raise ValueError("as_of must include a timezone offset")
    return parsed.astimezone(UTC).isoformat()


def _monitor_key(build: dict) -> tuple[str, str]:
    """The run tag that names what was monitored: the incumbent model, else (older build files) the build commit.

    A docs-only merge is a new build with the same incumbent; keying on the model keeps it from monitoring (and
    retraining) the same model again.
    """
    value = build.get("incumbent_model_version")
    if value is None:
        return "source_commit", build["source_commit"]
    if not isinstance(value, str) or not MODEL_VERSION_RE.fullmatch(value):
        raise AirflowFailException(
            "promiseops_build.json has an invalid incumbent_model_version; re-run airflow-sync"
        )
    return "model_version", value


def _counts_as_monitored(run: dict, now_ms: int) -> bool:
    """Finished runs count; a RUNNING one only while it is younger than the sensor timeout."""
    status = run["info"]["status"]
    if status == "RUNNING":
        return now_ms - int(run["info"].get("start_time") or 0) <= STALE_RUNNING_MS
    return status in MONITORED_STATUSES


def _already_monitored(build: dict, as_of: str) -> dict | None:
    """A monitor run (running or finished) of this build's incumbent model for this as_of, or None."""
    experiment = _experiment()
    if not experiment:
        return None
    expected = _canonical_as_of(as_of)
    tag, value = _monitor_key(build)
    runs = _mlflow(
        "runs/search",
        {
            "experiment_ids": [experiment["experiment_id"]],
            "filter": f"tags.mode = 'monitor' and tags.{tag} = '{value}' and params.as_of = '{expected}'",
            "max_results": 20,
            "order_by": ["attributes.start_time DESC"],
        },
    ).get("runs", [])
    now_ms = int(time.time() * 1000)
    for candidate in runs:
        if _counts_as_monitored(candidate, now_ms) and _params(candidate).get("as_of") == expected:
            return candidate
    return None


def _should_monitor(params: dict, build: dict) -> tuple[bool, str]:
    """Whether to queue monitor-train: always when forced, else only without an earlier run for this as_of."""
    if params.get("force"):
        return True, "force=True; monitoring"
    if not _mlflow_base():
        return True, "MLFLOW_TRACKING_URI is not available in Airflow; cannot check for an earlier run"
    as_of = params["as_of"]
    tag, value = _monitor_key(build)
    existing = _already_monitored(build, as_of)
    if existing is None:
        return True, f"no monitor run for as_of {as_of} and {tag} {value}; monitoring"
    info = existing["info"]
    return (
        False,
        f"monitor run {info['run_id']} ({info['status']}) already covers as_of {as_of} for {tag} {value}; skipping",
    )


def _readiness(run: dict | None) -> tuple[bool, str]:
    """Ready when the monitor run finished and, if retraining was recommended, the fit has an outcome."""
    if run is None:
        return False, "no monitor run of this commit yet"
    run_id, status, tags = run["info"]["run_id"], run["info"]["status"], _tags(run)
    if status in ("FAILED", "KILLED"):
        raise AirflowFailException(f"monitor run {run_id} ended {status}")
    if status != "FINISHED":
        return False, f"run {run_id} is {status}"
    retrain = tags.get("retrain_status", "not_recommended")
    if retrain == "failed":
        raise AirflowFailException(f"monitor run {run_id}: retraining failed")
    if retrain == "pending":
        return False, f"run {run_id} finished; retraining recommended, fit not finished yet"
    return True, f"run {run_id} finished, retrain_status {retrain}"


@dag(
    dag_id="promiseops_monitoring",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    tags=["promiseops", "monitoring"],
    # Defaults; a trigger's conf overrides them.
    params={**DEFAULT_CUTOFFS, "force": False},
)
def promiseops_monitoring():
    @task.short_circuit
    def needs_monitoring() -> bool:
        """Skip the run when this build's incumbent model already has a monitor run for this as_of."""
        proceed, reason = _should_monitor(get_current_context()["params"], json.loads(BUILD_FILE.read_text()))
        print(reason)
        return proceed

    @task(retries=2)
    def submit() -> dict:
        context = get_current_context()
        build = json.loads(BUILD_FILE.read_text())
        cutoffs = {key: context["params"][key] for key in DEFAULT_CUTOFFS}
        # Same DagRun, same request_id: a retried POST does not queue a second Job.
        request_id = "monitor-" + hashlib.sha256(context["dag_run"].run_id.encode()).hexdigest()[:24]
        body = {
            "image": build["worker_image"],
            "source_commit": build["source_commit"],
            "mode": "monitor-train",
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

    @task.sensor(poke_interval=60, timeout=SENSOR_TIMEOUT_S, mode="reschedule")
    def wait_for_monitor_run(job: dict) -> bool:
        """There is no Job status endpoint: wait for the worker's finished monitor run in MLflow."""
        if not _mlflow_base():
            raise RuntimeError(
                "MLFLOW_TRACKING_URI is not available in Airflow; check the run in the MLflow UI"
            )
        ready, reason = _readiness(_find(job))
        print(reason, "| gateway job", job["job"].get("job"), "| request_id", job["request_id"])
        return ready

    @task
    def summarize(job: dict) -> dict:
        run = _find(job)
        ready, reason = _readiness(run)
        if not ready:
            raise RuntimeError(reason)
        tags = _tags(run)
        result = {
            "monitor_run_id": run["info"]["run_id"],
            "retrain_recommended": tags.get("retrain_recommended") == "true",
            "retrain_status": tags.get("retrain_status"),
            "training_run_id": tags.get("training_run_id"),
            "model_version": tags.get("model_version"),
        }
        print("retrain_recommended:", result["retrain_recommended"])
        for reason in filter(None, tags.get("reasons", "").split(" | ")):
            print("reason:", reason)
        if result["retrain_recommended"]:
            print("retrained; training run id:", result["training_run_id"] or "none (see retrain_status)")
        print("MLflow:", json.dumps(result))
        return result

    gate = needs_monitoring()
    job = submit()
    gate >> job
    wait_for_monitor_run(job) >> summarize(job)


promiseops_monitoring()
