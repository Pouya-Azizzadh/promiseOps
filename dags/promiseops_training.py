"""Submit PromiseOps training to the company gateway and observe its MLflow run.

The Airflow scheduler does not train models and does not create Kubernetes Jobs.
The company gateway dispatches the immutable worker image to the team's namespace.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from airflow.sdk import dag, get_current_context, task
from airflow.sdk.exceptions import AirflowFailException

DAG_DIR = Path(__file__).resolve().parent
BUILD_FILE = DAG_DIR / "promiseops_build.json"
EXPERIMENT = "promiseops-late-delivery"
REGISTERED_MODEL = "promiseops-late-delivery"
SKEW_MS = 2 * 60 * 1000
SENSOR_POKE_SECONDS = 60
SENSOR_TIMEOUT_SECONDS = 3 * 60 * 60

# Same reference cutoffs used by the project's end-to-end test DAG.
# A manual trigger may override all three values.
DEFAULT_CUTOFFS = {
    "train_end": "2018-01-31T23:59:59-03:00",
    "validation_end": "2018-04-30T23:59:59-03:00",
    "as_of": "2018-06-29T23:59:59-03:00",
}

HASH_TAG = "training_code_sha256"
# A failed run also counts: retrying a crashing Job every 30 minutes would only fill the queue; use force.
TRAINED_STATUSES = ("RUNNING", "FINISHED", "FAILED", "KILLED")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_RE = re.compile(r"^.+@sha256:[0-9a-f]{64}$")
HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _parse_cutoff(name: str, value: str) -> datetime:
    """Parse an ISO-8601 timestamp and require an explicit timezone."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{name} must include a timezone offset")
    return parsed


def _canonical_cutoff(name: str, value: str) -> str:
    """Match the UTC ISO representation produced by contracts.instant().

    cohorts.resolve_cutoffs() converts all cutoffs to UTC, and training.py stores
    them with datetime.isoformat(). Comparing those values to the original
    America/Sao_Paulo-offset strings would fail even when they mean the same instant.
    """
    return _parse_cutoff(name, value).astimezone(UTC).isoformat()


def _gateway(path: str, body: dict | None = None) -> tuple[int, bytes]:
    """Call the company gateway; return HTTP errors as status/body for clear errors."""
    base = os.environ.get("COMPANY_GATEWAY_URL", "").rstrip("/")
    key = os.environ.get("COMPANY_FEED_KEY", "")
    if not base or not key:
        raise RuntimeError("COMPANY_GATEWAY_URL or COMPANY_FEED_KEY is not configured in Airflow")
    parts = urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("COMPANY_GATEWAY_URL must be an HTTP(S) URL")

    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        base + path,
        data=data,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST" if data is not None else "GET",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, response.read()
    except HTTPError as exc:
        return exc.code, exc.read()


def _mlflow_base() -> str:
    """Return the MLflow REST base while preserving an optional URL path prefix."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    parts = urlsplit(uri)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise RuntimeError("MLFLOW_TRACKING_URI is missing or is not an HTTP(S) URI")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}"


def _mlflow(path: str, body: dict | None = None, method: str | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = Request(
        f"{_mlflow_base()}/api/2.0/mlflow/{path.lstrip('/')}",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method=method or ("POST" if data is not None else "GET"),
    )
    with urlopen(request, timeout=30) as response:
        raw = response.read()
        return json.loads(raw or b"{}")


def _experiment() -> dict | None:
    """Return the training experiment; it may not exist before the first worker run."""
    try:
        return _mlflow("experiments/get-by-name?" + urlencode({"experiment_name": EXPERIMENT})).get(
            "experiment"
        )
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def _since_ms(dag_run) -> int:
    """Stable lower time bound, reused on retries of the same DagRun."""
    started = dag_run.start_date or dag_run.run_after
    if started is None:
        started = datetime.now(UTC)
    if started.tzinfo is None or started.utcoffset() is None:
        started = started.replace(tzinfo=UTC)
    return int(started.timestamp() * 1000) - SKEW_MS


def _tags(run: dict) -> dict[str, str]:
    return {item["key"]: item["value"] for item in run.get("data", {}).get("tags", [])}


def _params(run: dict) -> dict[str, str]:
    return {item["key"]: item["value"] for item in run.get("data", {}).get("params", [])}


def _find_run(job: dict, airflow_run_id: str) -> tuple[dict | None, list[dict]]:
    """Find this DagRun's worker run and its registered model versions."""
    experiment = _experiment()
    if experiment is None:
        return None, []

    result = _mlflow(
        "runs/search",
        {
            "experiment_ids": [experiment["experiment_id"]],
            "filter": (
                f"tags.source_commit = '{job['source_commit']}' "
                f"and attributes.start_time >= {job['since_ms']}"
            ),
            "max_results": 100,
            "order_by": ["attributes.start_time DESC"],
        },
    )

    expected_cutoffs = {key: _canonical_cutoff(key, job[key]) for key in DEFAULT_CUTOFFS}
    matching_runs = []
    for candidate in result.get("runs", []):
        params = _params(candidate)
        if all(params.get(f"cutoff.{key}") == expected_cutoffs[key] for key in DEFAULT_CUTOFFS):
            matching_runs.append(candidate)

    # Prefer the run already associated with this DagRun. Otherwise claim the
    # newest unclaimed run in this commit/time/cutoff window.
    run = next(
        (item for item in matching_runs if _tags(item).get("airflow_run_id") == airflow_run_id),
        None,
    )
    if run is None:
        run = next(
            (item for item in matching_runs if not _tags(item).get("airflow_run_id")),
            None,
        )
    if run is None:
        return None, []

    run_id = run["info"]["run_id"]
    versions_path = "model-versions/search?" + urlencode({"filter": f"run_id = '{run_id}'"})
    versions = _mlflow(versions_path).get("model_versions", [])
    return run, versions


def _read_build() -> dict:
    """Read the build info published beside the DAG by airflow-sync."""
    if not BUILD_FILE.is_file():
        raise FileNotFoundError(
            f"{BUILD_FILE.name} is missing; run the protected pipeline "
            "and airflow-sync after build-worker-image"
        )
    return json.loads(BUILD_FILE.read_text(encoding="utf-8"))


def _require_code_hash(build: dict) -> str:
    value = build.get(HASH_TAG)
    if not isinstance(value, str) or not HASH_RE.fullmatch(value):
        raise AirflowFailException(
            f"promiseops_build.json has no valid {HASH_TAG}; "
            "re-run airflow-sync from a pipeline that includes it"
        )
    return value


def _already_trained(code_hash: str, cutoffs: dict) -> dict | None:
    """Return any recorded run (running, finished or failed) of this training code and these cutoffs, or None."""
    experiment = _experiment()
    if experiment is None:
        return None
    result = _mlflow(
        "runs/search",
        {
            "experiment_ids": [experiment["experiment_id"]],
            "filter": f"tags.{HASH_TAG} = '{code_hash}'",
            "max_results": 100,
            "order_by": ["attributes.start_time DESC"],
        },
    )
    expected = {key: _canonical_cutoff(key, cutoffs[key]) for key in DEFAULT_CUTOFFS}
    for candidate in result.get("runs", []):
        if candidate.get("info", {}).get("status") not in TRAINED_STATUSES:
            continue
        params = _params(candidate)
        if all(params.get(f"cutoff.{key}") == expected[key] for key in DEFAULT_CUTOFFS):
            return candidate
    return None


def _claim_run(run: dict, job: dict, airflow_run_id: str) -> None:
    """Tag the selected run so subsequent sensor polls resolve the same run."""
    run_id = run["info"]["run_id"]
    tags = _tags(run)
    existing_owner = tags.get("airflow_run_id")
    if existing_owner not in (None, airflow_run_id):
        raise AirflowFailException("The matching MLflow run is already claimed by another Airflow run")

    for key, value in (
        ("airflow_dag", "promiseops_training"),
        ("airflow_run_id", airflow_run_id),
        ("gateway_request_id", job["request_id"]),
        (HASH_TAG, job[HASH_TAG]),
    ):
        if tags.get(key) != value:
            _mlflow(
                "runs/set-tag",
                {"run_id": run_id, "key": key, "value": value},
            )


def _readiness(run: dict | None, versions: list[dict]) -> tuple[bool, str]:
    if run is None:
        return False, "waiting for the worker to create its MLflow run"

    info = run["info"]
    tags = _tags(run)
    status = info.get("status")
    decision = tags.get("gate_decision")

    if status in ("FAILED", "KILLED"):
        raise AirflowFailException(f"Worker MLflow run {info.get('run_id')} ended with {status}")
    if status != "FINISHED":
        return False, f"worker MLflow run {info.get('run_id')} is {status}"
    if decision not in ("accept", "reject"):
        raise AirflowFailException(
            f"Worker run {info.get('run_id')} finished without a valid gate_decision tag"
        )

    if decision == "accept":
        matching_versions = [
            version
            for version in versions
            if version.get("name") == REGISTERED_MODEL
            and str(version.get("run_id")) == str(info.get("run_id"))
        ]
        if not matching_versions:
            return (
                False,
                "candidate accepted; waiting for its MLflow model-version registration",
            )

    return (
        True,
        (f"worker run {info.get('run_id')} finished; gate={decision}; registered_versions={len(versions)}"),
    )


@dag(
    dag_id="promiseops_training",
    schedule="*/30 * * * *",
    start_date=datetime(2026, 1, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    tags=["promiseops", "training", "mlflow"],
    params={**DEFAULT_CUTOFFS, "force": False},
)
def promiseops_training():
    @task.short_circuit
    def needs_training() -> bool:
        """Skip the run when this training code already has a run for these cutoffs."""
        params = get_current_context()["params"]
        code_hash = _require_code_hash(_read_build())
        if params.get("force"):
            print(f"force=True; training {HASH_TAG}={code_hash}")
            return True
        cutoffs = {name: params[name] for name in DEFAULT_CUTOFFS}
        existing = _already_trained(code_hash, cutoffs)
        if existing is not None:
            info = existing["info"]
            print(
                f"{HASH_TAG}={code_hash} already has MLflow run {info.get('run_id')} "
                f"({info.get('status')}) for these cutoffs; skipping"
            )
            return False
        print(f"no recorded run for {HASH_TAG}={code_hash}; training")
        return True

    @task
    def prepare_training_request() -> dict:
        """Validate cutoffs and read immutable worker build metadata."""
        context = get_current_context()
        params = context["params"]
        cutoffs = {name: params[name] for name in DEFAULT_CUTOFFS}

        train_end = _parse_cutoff("train_end", cutoffs["train_end"])
        validation_end = _parse_cutoff("validation_end", cutoffs["validation_end"])
        as_of = _parse_cutoff("as_of", cutoffs["as_of"])
        if not train_end < validation_end <= as_of:
            raise AirflowFailException("Invalid cutoff order: expected train_end < validation_end <= as_of")

        build = _read_build()
        code_hash = _require_code_hash(build)
        worker_image = build.get("worker_image", "")
        source_commit = build.get("source_commit", "")
        if not IMAGE_RE.fullmatch(worker_image):
            raise ValueError("promiseops_build.json worker_image must use an immutable @sha256 digest")
        if not COMMIT_RE.fullmatch(source_commit):
            raise ValueError("promiseops_build.json source_commit must be a full 40-character lowercase SHA")

        dag_run = context["dag_run"]
        # Stable across retries: the gateway must honor this as an idempotency key.
        request_id = "train-" + hashlib.sha256(dag_run.run_id.encode("utf-8")).hexdigest()[:32]
        return {
            "image": worker_image,
            "source_commit": source_commit,
            "mode": "train",
            "request_id": request_id,
            HASH_TAG: code_hash,
            **cutoffs,
            "since_ms": _since_ms(dag_run),
        }

    @task(retries=2, retry_delay=timedelta(minutes=2))
    def submit_training_job(request: dict) -> dict:
        """Submit the request; the gateway creates and queues the worker Job."""
        body_keys = (
            "image",
            "source_commit",
            "mode",
            "request_id",
            *DEFAULT_CUTOFFS,
        )
        body = {key: request[key] for key in body_keys}
        status, raw = _gateway("/training", body)
        try:
            response = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            response = {"response_text": raw.decode("utf-8", errors="replace")[:500]}

        # Avoid printing credentials or the full environment; these are safe
        # request identifiers and immutable build/cutoff metadata only.
        print(
            "POST /training",
            json.dumps(
                {
                    "http_status": status,
                    "job": response.get("job"),
                    "namespace": response.get("namespace"),
                    "status": response.get("status"),
                    "request_id": request["request_id"],
                    "source_commit": request["source_commit"],
                    "image": request["image"],
                    "cutoffs": {key: request[key] for key in DEFAULT_CUTOFFS},
                }
            ),
        )
        if 400 <= status < 500 and status != 429:
            raise AirflowFailException(
                f"Gateway POST /training rejected the request with HTTP {status}: {response}"
            )
        if status != 202:
            raise RuntimeError(f"Gateway POST /training returned HTTP {status}: {response}")
        if not response.get("job"):
            raise RuntimeError("Gateway returned HTTP 202 without a job name")

        return {
            "request_id": request["request_id"],
            "source_commit": request["source_commit"],
            "since_ms": request["since_ms"],
            HASH_TAG: request[HASH_TAG],
            **{key: request[key] for key in DEFAULT_CUTOFFS},
            "job": response,
        }

    @task.sensor(
        poke_interval=SENSOR_POKE_SECONDS,
        timeout=SENSOR_TIMEOUT_SECONDS,
        mode="reschedule",
    )
    def wait_for_training(job: dict) -> bool:
        """Poll MLflow; the scheduler does not query Kubernetes directly."""
        airflow_run_id = get_current_context()["dag_run"].run_id
        run, versions = _find_run(job, airflow_run_id)
        if run is not None:
            _claim_run(run, job, airflow_run_id)
        ready, reason = _readiness(run, versions)
        print(
            reason,
            "| gateway_job=",
            job["job"].get("job"),
            "| request_id=",
            job["request_id"],
        )
        return ready

    @task
    def report_training_result(job: dict) -> dict:
        """Return the run identity, gate decision, metrics and registered version."""
        airflow_run_id = get_current_context()["dag_run"].run_id
        run, versions = _find_run(job, airflow_run_id)
        ready, reason = _readiness(run, versions)
        if not ready or run is None:
            raise AirflowFailException(reason)

        _claim_run(run, job, airflow_run_id)
        tags = _tags(run)
        info = run["info"]
        data = run.get("data", {})
        result = {
            "mlflow_run_id": info.get("run_id"),
            "mlflow_status": info.get("status"),
            "source_commit": job["source_commit"],
            "request_id": job["request_id"],
            "gate_decision": tags.get("gate_decision"),
            "model_version": tags.get("model_version"),
            "model_sha256": tags.get("model_sha256"),
            "champion_version": tags.get("champion_version"),
            "registered_versions": [
                {"name": item.get("name"), "version": item.get("version")} for item in versions
            ],
            "params": data.get("params", []),
            "metrics": data.get("metrics", []),
        }
        print("Training result:", json.dumps(result, default=str))
        return result

    gate = needs_training()
    request = prepare_training_request()
    gate >> request
    submitted = submit_training_job(request)
    completed = wait_for_training(submitted)
    result = report_training_result(submitted)
    completed >> result


promiseops_training()
