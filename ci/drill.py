"""Incident drills on the API Deployment, with a timeline of ready replicas for the evidence.

  python ci/drill.py --env prod --action delete-one-pod    # one pod goes; the Deployment replaces it
  python ci/drill.py --env prod --action delete-all-pods   # readiness drops to 0; the alert fires and then clears
  python ci/drill.py --env prod --action failed-rollout    # a rollout that cannot become ready; Helm --atomic rolls back
  python ci/drill.py --env prod --action mlflow-down       # MLflow unreachable: the pods keep predicting from the bundle
  python ci/drill.py --env prod --action version-replay    # same request_id, same body, also after a version change
  python ci/drill.py --env prod --action run-cronjob       # one Job from the scoring CronJob, result rejoined

The pod drills print `t+Ns ready R/D` every 5 s (R ready, D desired replicas) until the Deployment is fully ready again,
at most --watch seconds; they delete pods only. The two rollout drills run `helm upgrade --reuse-values` with an
`api.extraEnv` fault, print the same timeline while Helm works, and finish with the release on the digest it started on
(`mlflow-down` always restores the previous revision itself). Everything that calls the API (the contract smoke, the
replay) runs as a Job inside the namespace with the secret runtime-config; CI never sees the key.

version-replay: POST /predict with --request-id (default drill-replay-1) for --order-id (default: the newest released
order, as the smoke picks it), print the body and save it to --replay-file. With --expect (a replay.json path, or the
JSON object itself, of an earlier run, e.g. before a deploy), order id and request id come from it and any
difference fails the drill.
The variables REPLAY_REQUEST_ID, REPLAY_ORDER_ID and REPLAY_EXPECT are defaults for the three options.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import incluster
import smoke
from smoke import SERVICE_URL, explain, run

import deploy

DEPLOYMENT = deploy.DEPLOYMENT
SELECTOR = "app.kubernetes.io/component=api"
CRONJOB = f"{deploy.RELEASE}-scoring"
POLL_S = 5
SAFE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")  # contracts.SAFE_ID
DEFAULT_REQUEST_ID = "drill-replay-1"
BROKEN_RELEASE_DIR = "/nonexistent"
DEAD_MLFLOW = "http://127.0.0.1:9"  # nothing listens on the discard port
FAILED_ROLLOUT_TIMEOUT = "120s"
MLFLOW_DOWN_TIMEOUT = "180s"
RESTORE_TIMEOUT = "180s"
BODY_PREFIX = "REPLAY_BODY "

# Runs in the pod: one POST /predict with a chosen request_id; the drill prints, saves and compares the body.
REPLAY = """
import json, os, sys
from datetime import UTC, datetime
import httpx
from sqlalchemy import create_engine, text
from promiseops.db import normalize_database_url

order_id = os.environ.get("REPLAY_ORDER_ID", "")
if not order_id:
    as_of = os.environ.get("PROMISEOPS_AS_OF") or datetime.now(UTC).isoformat()
    engine = create_engine(normalize_database_url(os.environ["PROMISEOPS_DATABASE_URL"]))
    with engine.connect() as conn:
        order_id = conn.execute(
            text("SELECT order_id FROM orders WHERE approved_at <= :as_of ORDER BY approved_at DESC, order_id LIMIT 1"),
            {"as_of": as_of},
        ).scalar()
    engine.dispose()
if order_id is None:
    print("replay: no released order in the database")
    sys.exit(1)
request_id = os.environ["REPLAY_REQUEST_ID"]
print(f"replay: POST /predict order_id={order_id} request_id={request_id}", flush=True)
response = httpx.post(
    os.environ["REPLAY_URL"] + "/predict",
    json={"order_id": order_id, "request_id": request_id},
    headers={"X-API-Key": os.environ["PROMISEOPS_API_KEY"]},
    timeout=15,
)
print(f"replay: status {response.status_code}")
if response.status_code != 200:
    print(response.text[:300])
    sys.exit(1)
print("REPLAY_BODY " + json.dumps(response.json(), sort_keys=True))
"""


def ready(namespace: str) -> tuple[int, int]:
    path = "jsonpath={.status.readyReplicas},{.spec.replicas}"
    out = run(["kubectl", "get", "deployment", DEPLOYMENT, "-n", namespace, "-o", path])
    ready_s, _, desired_s = out.strip().partition(",")
    return int(ready_s or 0), int(desired_s or 0)


def pods(namespace: str) -> list[str]:
    out = run(
        [
            "kubectl",
            "get",
            "pods",
            "-n",
            namespace,
            "-l",
            SELECTOR,
            "-o",
            "jsonpath={.items[*].metadata.name}",
        ]
    )
    return sorted(out.split())


def deployed_image(namespace: str) -> str:
    path = "jsonpath={.spec.template.spec.containers[0].image}"
    return run(["kubectl", "get", "deployment", DEPLOYMENT, "-n", namespace, "-o", path]).strip()


def env_value(namespace: str, name: str) -> str:
    """Value of one env entry of the API container ('' when the Deployment does not set it)."""
    path = f'jsonpath={{.spec.template.spec.containers[0].env[?(@.name=="{name}")].value}}'
    return run(["kubectl", "get", "deployment", DEPLOYMENT, "-n", namespace, "-o", path]).strip()


def history(namespace: str) -> list[dict]:
    out = deploy.run(["helm", "history", deploy.RELEASE, "-n", namespace, "-o", "json"], capture=True)
    return sorted(json.loads(out), key=lambda entry: entry["revision"])


@dataclass
class State:
    revision: int
    image: str
    digest: str
    ready: int
    desired: int
    env: str  # value of the env entry the drill changes

    def line(self) -> str:
        return f"helm revision {self.revision}, digest {self.digest}, ready {self.ready}/{self.desired}"


def snapshot(namespace: str, env_name: str) -> State:
    revisions = history(namespace)
    if not revisions:
        raise RuntimeError(f"no Helm history for {deploy.RELEASE} in {namespace}")
    image = deployed_image(namespace)
    r, d = ready(namespace)
    return State(
        revisions[-1]["revision"], image, image.rpartition("@")[2], r, d, env_value(namespace, env_name)
    )


def wait_ready(namespace: str, watch_s: int, poll_s: int) -> bool:
    """Print `t+Ns ready R/D` until the Deployment is fully ready again (at most watch_s)."""
    started = time.monotonic()
    while True:
        r, d = ready(namespace)
        print(f"t+{int(time.monotonic() - started):3d}s ready {r}/{d}", flush=True)
        if d and r >= d:
            return True
        if time.monotonic() - started >= watch_s:
            return False
        time.sleep(poll_s)


def helm_upgrade_with_fault(namespace: str, extra_env: list[dict], timeout: str, poll_s: int) -> int:
    """helm upgrade --reuse-values with api.extraEnv; prints the ready replicas every poll_s while Helm works."""
    deploy.prune_history(namespace)
    args = [
        "helm",
        "upgrade",
        deploy.RELEASE,
        deploy.CHART,
        "-n",
        namespace,
        "--reuse-values",
        "--set-json",
        "api.extraEnv=" + json.dumps(extra_env, separators=(",", ":")),
        "--atomic",
        "--wait",
        "--timeout",
        timeout,
    ]
    print("+", shlex.join(args), flush=True)
    limit_s = (
        int(timeout.rstrip("s")) * 2 + 60
    )  # --atomic may wait the timeout twice: the rollout, then the rollback
    started = time.monotonic()
    with tempfile.TemporaryFile("w+") as out:
        proc = subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, text=True)
        while proc.poll() is None:
            elapsed = int(time.monotonic() - started)
            try:
                r, d = ready(namespace)
                print(f"t+{elapsed:3d}s helm running ready {r}/{d}", flush=True)
            except RuntimeError as exc:
                print(f"t+{elapsed:3d}s helm running ready unavailable: {exc}", flush=True)
            if elapsed > limit_s:
                proc.kill()
                proc.wait()
                print("helm killed after the watchdog limit", flush=True)
                break
            time.sleep(poll_s)
        out.seek(0)
        lines = out.read().strip().splitlines()
    print(f"t+{int(time.monotonic() - started):3d}s helm exited {proc.returncode}", flush=True)
    for line in lines[-3:]:
        print("helm:", line[:300], flush=True)
    return proc.returncode


def restore(namespace: str, revision: int) -> None:
    """Make `revision` the live one again, unless Helm already did (the latest revision is a rollback to it)."""
    latest = history(namespace)[-1]
    same = (
        latest["revision"] == revision or latest.get("description", "").strip() == f"Rollback to {revision}"
    )
    if same and latest.get("status") == "deployed":
        print(f"release is already on revision {revision} (latest revision {latest['revision']})")
        return
    deploy.prune_history(namespace)  # the rollback writes a revision too; `revision` is among the newest kept
    deploy.run(
        [
            "helm",
            "rollback",
            deploy.RELEASE,
            str(revision),
            "-n",
            namespace,
            "--wait",
            "--timeout",
            RESTORE_TIMEOUT,
        ]
    )


def check(ok: bool, text: str) -> bool:
    print(f"{'ok  ' if ok else 'FAIL'} {text}", flush=True)
    return ok


def require_healthy(before: State) -> None:
    if before.desired == 0 or before.ready < before.desired:
        raise RuntimeError(
            f"{DEPLOYMENT} is not fully ready ({before.ready}/{before.desired}); drill not started"
        )


def confirm_restored(namespace: str, before: State, env_name: str, args) -> bool:
    """Ready again, the digest it started on and the fault gone from the Deployment."""
    recovered = wait_ready(namespace, args.watch, args.poll)
    after = snapshot(namespace, env_name)
    print(f"after:  {after.line()}", flush=True)
    return all(
        [
            check(recovered and after.ready >= after.desired > 0, f"ready {after.ready}/{after.desired}"),
            check(after.digest == before.digest, f"digest unchanged ({after.digest})"),
            check(after.env == before.env, f"{env_name} back to {before.env or '(from runtime-config)'}"),
        ]
    )


def failed_rollout(namespace: str, args) -> int:
    """A rollout whose pods can never become ready; Helm --atomic must roll it back by itself."""
    before = snapshot(namespace, "PROMISEOPS_RELEASE_DIR")
    print(f"before: {before.line()}", flush=True)
    require_healthy(before)
    fault = [{"name": "PROMISEOPS_RELEASE_DIR", "value": BROKEN_RELEASE_DIR}]
    print(
        f"{time.strftime('%H:%M:%S', time.gmtime())}Z upgrading with PROMISEOPS_RELEASE_DIR={BROKEN_RELEASE_DIR}",
        flush=True,
    )
    rc = helm_upgrade_with_fault(namespace, fault, FAILED_ROLLOUT_TIMEOUT, args.poll)
    ok = check(
        rc != 0,
        "helm reported the broken rollout as failed" if rc else "helm upgrade succeeded (it must not)",
    )
    entries = [e for e in history(namespace) if e["revision"] > before.revision]
    for e in entries:
        print(
            f"history: revision {e['revision']} {e.get('status')}: {str(e.get('description', ''))[:120]}",
            flush=True,
        )
    ok &= check(any(e.get("status") == "failed" for e in entries), "helm history shows the failed revision")
    ok &= check(
        any(e.get("description", "").strip() == f"Rollback to {before.revision}" for e in entries),
        f"helm history shows the automatic rollback to revision {before.revision}",
    )
    ok &= confirm_restored(namespace, before, "PROMISEOPS_RELEASE_DIR", args)
    if not ok:
        print(
            "recovery NOT confirmed; restoring the previous revision by hand so the release is not left broken",
            flush=True,
        )
        try:
            restore(namespace, before.revision)
        except RuntimeError as exc:
            print(f"manual restore failed: {exc}", flush=True)
    print(
        f"{time.strftime('%H:%M:%S', time.gmtime())}Z "
        + ("automatic recovery confirmed" if ok else "recovery NOT confirmed")
    )
    return 0 if ok else 1


def contract_smoke(env: str, image: str) -> bool:
    """ci/smoke.py's Job (acceptance/live_api.py against the Service) on the digest the Deployment runs."""
    repository, _, digest = image.rpartition("@")
    with tempfile.TemporaryDirectory() as tmp:
        build = Path(tmp) / "build.json"
        build.write_text(json.dumps({"containerimage.digest": digest}), encoding="utf-8")
        return smoke.main(["--env", env, "--build", str(build), "--image-repo", repository]) == 0


def mlflow_down(namespace: str, env: str, args) -> int:
    """MLflow unreachable: pods already running the baked bundle keep serving; then back to the previous revision."""
    before = snapshot(namespace, "MLFLOW_TRACKING_URI")
    print(f"before: {before.line()}", flush=True)
    require_healthy(before)
    ok = False
    try:
        fault = [{"name": "MLFLOW_TRACKING_URI", "value": DEAD_MLFLOW}]
        print(
            f"{time.strftime('%H:%M:%S', time.gmtime())}Z upgrading with MLFLOW_TRACKING_URI={DEAD_MLFLOW}",
            flush=True,
        )
        rc = helm_upgrade_with_fault(namespace, fault, MLFLOW_DOWN_TIMEOUT, args.poll)
        if rc != 0:
            raise RuntimeError("helm upgrade with MLflow unreachable failed (--atomic rolled it back)")
        if not wait_ready(namespace, args.watch, args.poll):
            raise RuntimeError("Deployment not fully ready with MLflow unreachable")
        live = env_value(namespace, "MLFLOW_TRACKING_URI")
        if live != DEAD_MLFLOW:
            raise RuntimeError(
                f"Deployment has MLFLOW_TRACKING_URI={live!r}, expected the unreachable {DEAD_MLFLOW}"
            )
        print(
            f"ready with MLFLOW_TRACKING_URI={live}; running the contract smoke in the namespace", flush=True
        )
        if not contract_smoke(env, deployed_image(namespace)):
            raise RuntimeError("contract smoke FAILED while MLflow was unreachable")
        print(
            f"contract smoke passed with MLflow unreachable ({DEAD_MLFLOW}): /readyz 200, /predict 200 and idempotent",
            flush=True,
        )
        ok = True
    finally:
        print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z restoring revision {before.revision}", flush=True)
        try:
            restore(namespace, before.revision)
            ok = confirm_restored(namespace, before, "MLFLOW_TRACKING_URI", args) and ok
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            print(f"error: restore failed: {exc}", flush=True)
            ok = False
    return 0 if ok else 1


def job_suffix() -> str:
    return os.environ.get("CI_JOB_ID") or os.environ.get("CI_PIPELINE_ID") or str(int(time.time()))


def job_log(name: str, namespace: str) -> str:
    return run(["kubectl", "logs", f"job/{name}", "-n", namespace])


def load_expected(value: str) -> dict:
    """The expected body from a file path, or inline when the value is a JSON object string."""
    inline = value.lstrip().startswith("{")
    label = "the inline JSON" if inline else value
    try:
        expected = json.loads(value if inline else Path(value).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot read the expected replay body from {label}") from exc
    if isinstance(expected, dict):
        return expected
    raise ValueError(f"{label} is not a /predict response body")


def version_replay(namespace: str, args) -> int:
    """One POST /predict with a fixed request_id from a Job in the namespace; compare with an earlier body."""
    expected = load_expected(args.expect) if args.expect else None
    expected_from = "the inline JSON" if args.expect and args.expect.lstrip().startswith("{") else args.expect
    request_id = args.request_id or (expected or {}).get("request_id") or DEFAULT_REQUEST_ID
    order_id = args.order_id or (expected or {}).get("order_id") or ""
    for label, value in (("request id", request_id), ("order id", order_id)):
        if value and not SAFE_ID_RE.fullmatch(str(value)):
            raise ValueError(f"{label} must match {SAFE_ID_RE.pattern}")
    image = deployed_image(namespace)
    print(f"serving {image}", flush=True)
    name = f"promiseops-replay-{job_suffix()}"
    spec = incluster.manifests(
        name,
        namespace,
        image,
        files={"replay.py": REPLAY},
        command=["python", "/job/replay.py"],
        env={
            "REPLAY_URL": SERVICE_URL,
            "REPLAY_REQUEST_ID": str(request_id),
            "REPLAY_ORDER_ID": str(order_id),
        },
        deadline_s=300,
        resources={
            "requests": {"cpu": "50m", "memory": "128Mi"},
            "limits": {"cpu": "200m", "memory": "224Mi"},
        },
    )
    run(["kubectl", "apply", "-f", "-"], stdin=json.dumps(spec))
    print(f"replay job {namespace}/{name}", flush=True)
    state = incluster.watch(name, namespace, 300, 0, with_scale=False)
    body = None
    try:
        log = job_log(name, namespace)
        for line in log.splitlines():
            print("replay log:", line[:300])
            if line.startswith(BODY_PREFIX):
                body = json.loads(line[len(BODY_PREFIX) :])
    except (RuntimeError, ValueError) as exc:
        print(f"replay log unavailable: {exc}")
    if state != "succeeded":
        explain(name, namespace)
    run(["kubectl", "delete", "configmap", name, "-n", namespace, "--ignore-not-found"])
    if state != "succeeded" or body is None:
        print("replay FAILED")
        return 1
    Path(args.replay_file).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"replay body: {json.dumps(body, sort_keys=True)}")
    print(f"replay saved: {args.replay_file}")
    if expected is not None and body != expected:
        print(f"replay DIFFERS from {expected_from}")
        print("expected:", json.dumps(expected, sort_keys=True))
        print("actual:  ", json.dumps(body, sort_keys=True))
        return 1
    if expected is not None:
        print(f"replay passed: identical to {expected_from} (model_version {body.get('model_version')})")
    else:
        print("replay passed (no --expect: nothing compared)")
    return 0


def run_cronjob(namespace: str, args) -> int:
    """A Job made from the scoring CronJob, exactly as the schedule would run it."""
    name = f"{CRONJOB}-drill-{job_suffix()}"
    run(["kubectl", "create", "job", f"--from=cronjob/{CRONJOB}", name, "-n", namespace])
    print(f"job {namespace}/{name} from cronjob/{CRONJOB}", flush=True)
    state = incluster.watch(name, namespace, 1800, 0, with_scale=False)
    log = ""
    try:
        log = job_log(name, namespace)
    except RuntimeError as exc:
        print(f"score log unavailable: {exc}")
    if state != "succeeded":
        explain(name, namespace)
    result = incluster.score_result(log)
    incluster.report_score(log, Path(args.result_file))
    ok = state == "succeeded" and result is not None
    print("run-cronjob " + ("passed" if ok else "FAILED"))
    return 0 if ok else 1


ACTIONS = [
    "delete-one-pod",
    "delete-all-pods",
    "failed-rollout",
    "mlflow-down",
    "version-replay",
    "run-cronjob",
]


def delete_pods(namespace: str, args) -> int:
    before = pods(namespace)
    r, d = ready(namespace)
    print(f"before: ready {r}/{d}, pods {' '.join(before)}", flush=True)
    if not before:
        raise RuntimeError(f"no {DEPLOYMENT} pods in {namespace}")
    victims = before[:1] if args.action == "delete-one-pod" else before
    print(f"{time.strftime('%H:%M:%S', time.gmtime())}Z deleting {' '.join(victims)}", flush=True)
    run(["kubectl", "delete", "pod", *victims, "-n", namespace, "--wait=false"])
    started = time.monotonic()
    recovered = False
    while time.monotonic() - started < args.watch:
        time.sleep(args.poll)
        r, d = ready(namespace)
        current = pods(namespace)
        print(f"t+{int(time.monotonic() - started):3d}s ready {r}/{d} pods {len(current)}", flush=True)
        if d and r >= d and not set(victims) & set(current):
            recovered = True
            break
    print(
        f"{time.strftime('%H:%M:%S', time.gmtime())}Z "
        + ("recovered" if recovered else "NOT recovered in time")
    )
    return 0 if recovered else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", choices=["staging", "prod"], required=True)
    parser.add_argument("--action", choices=ACTIONS, required=True)
    parser.add_argument("--watch", type=int, default=300, help="seconds to wait for ready replicas")
    parser.add_argument("--poll", type=int, default=POLL_S, help="seconds between timeline lines")
    parser.add_argument("--request-id", default=os.environ.get("REPLAY_REQUEST_ID") or None)
    parser.add_argument("--order-id", default=os.environ.get("REPLAY_ORDER_ID") or None)
    parser.add_argument("--expect", default=os.environ.get("REPLAY_EXPECT") or None, metavar="FILE|JSON")
    parser.add_argument("--replay-file", default="replay.json")
    parser.add_argument("--result-file", default="score-result.json")
    args = parser.parse_args(argv)
    team = os.environ.get("TEAM")
    if not team:
        print("error: TEAM is not set")
        return 2
    namespace = f"{team}-{args.env}"
    try:
        if args.action == "failed-rollout":
            return failed_rollout(namespace, args)
        if args.action == "mlflow-down":
            return mlflow_down(namespace, args.env, args)
        if args.action == "version-replay":
            return version_replay(namespace, args)
        if args.action == "run-cronjob":
            return run_cronjob(namespace, args)
        return delete_pods(namespace, args)
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
