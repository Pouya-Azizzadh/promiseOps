"""Run a one-off Job inside a team namespace on the deployed app image, with the staff runtime secret.

  python ci/incluster.py load  --env prod --build build.json --rps 10 --seconds 180 --watch-after 300
  python ci/incluster.py score --env prod --build build.json --as-of 2018-08-01T00:00:00-03:00 --window-hours 168

`load` runs the staff load test (acceptance/load.py) against the Service from inside the namespace with released
orders from the database, and prints the HPA replicas and CPU every 15 s during and after the run. `score` runs
`promiseops score` once (the prod CronJob scores on the data clock, `--as-of data`). CI sees only Job status, the HPA and
the final log lines; the API key and database URL stay in runtime-config.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke import FAILED_CONDITION, IMAGE_REPO_RE, SERVICE_URL, explain, read_digest, run

WATCH_EVERY_S = 15

RUN_LOAD = """
import json, os, subprocess, sys
from datetime import UTC, datetime
from sqlalchemy import create_engine, text
from promiseops.db import normalize_database_url

as_of = os.environ.get("PROMISEOPS_AS_OF") or datetime.now(UTC).isoformat()
engine = create_engine(normalize_database_url(os.environ["PROMISEOPS_DATABASE_URL"]))
with engine.connect() as conn:
    ids = conn.execute(
        text("SELECT order_id FROM orders WHERE approved_at <= :as_of ORDER BY approved_at DESC, order_id LIMIT 500"),
        {"as_of": as_of},
    ).scalars().all()
engine.dispose()
with open("/tmp/ids.json", "w") as fh:
    json.dump(list(ids), fh)
print(f"load: {len(ids)} released order ids", flush=True)
sys.exit(subprocess.call([sys.executable, "/job/load.py", "--url", os.environ["TARGET_URL"], "--order-ids",
                          "/tmp/ids.json", "--rps", os.environ["LOAD_RPS"], "--seconds", os.environ["LOAD_SECONDS"],
                          "--output", "/tmp/out.json"]))
"""


def manifests(name, namespace, image, *, files, command, env, deadline_s, resources):
    labels = {"app.kubernetes.io/name": "promiseops-oneoff", "promiseops/oneoff": name}
    items = []
    mounts, volumes = (
        [{"name": "tmp", "mountPath": "/tmp"}],
        [{"name": "tmp", "emptyDir": {"sizeLimit": "64Mi"}}],
    )
    if files:
        items.append(
            {
                "apiVersion": "v1",
                "kind": "ConfigMap",
                "metadata": {"name": name, "namespace": namespace, "labels": labels},
                "data": files,
            }
        )
        mounts.append({"name": "job", "mountPath": "/job", "readOnly": True})
        volumes.append({"name": "job", "configMap": {"name": name}})
    container = {
        "name": "oneoff",
        "image": image,
        "command": command,
        "envFrom": [{"secretRef": {"name": "runtime-config"}}],
        "env": [{"name": k, "value": v} for k, v in env.items()],
        "volumeMounts": mounts,
        "resources": resources,
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        },
    }
    items.append(
        {
            "apiVersion": "batch/v1",
            "kind": "Job",
            "metadata": {"name": name, "namespace": namespace, "labels": labels},
            "spec": {
                "backoffLimit": 0,
                "activeDeadlineSeconds": deadline_s,
                "ttlSecondsAfterFinished": 86400,
                "template": {
                    "metadata": {"labels": labels},
                    "spec": {
                        "restartPolicy": "Never",
                        # Staff admission policy promiseops-pods rejects pods with a projected API token.
                        "automountServiceAccountToken": False,
                        "imagePullSecrets": [{"name": "registry-pull"}],
                        "securityContext": {
                            "runAsNonRoot": True,
                            "runAsUser": 10001,
                            "seccompProfile": {"type": "RuntimeDefault"},
                        },
                        "containers": [container],
                        "volumes": volumes,
                    },
                },
            },
        }
    )
    return {"apiVersion": "v1", "kind": "List", "items": items}


def job_state(name, namespace):
    path = "jsonpath={.status.succeeded},{.status.failed}," + FAILED_CONDITION + ".status}"
    succeeded, failed, condition = (
        run(["kubectl", "get", "job", name, "-n", namespace, "-o", path]).split(",") + ["", "", ""]
    )[:3]
    if succeeded.strip() not in ("", "0"):
        return "succeeded"
    if failed.strip() not in ("", "0") or condition.strip() == "True":
        return "failed"
    return "running"


def scale_line(namespace):
    """HPA current/desired replicas, CPU % of request, and ready API pods; empty fields when not available."""
    hpa = run(
        [
            "kubectl",
            "get",
            "hpa",
            "promiseops-api",
            "-n",
            namespace,
            "-o",
            (
                "jsonpath={.status.currentReplicas},{.status.desiredReplicas},"
                "{.status.currentMetrics[0].resource.current.averageUtilization}"
            ),
        ]
    )
    current, desired, cpu = (part.strip() for part in (hpa.split(",") + ["", "", ""])[:3])
    ready = run(
        [
            "kubectl",
            "get",
            "deployment",
            "promiseops-api",
            "-n",
            namespace,
            "-o",
            "jsonpath={.status.readyReplicas}",
        ]
    ).strip()
    return f"hpa {current or '?'}/{desired or '?'} cpu {cpu or '?'}% ready {ready or 0}"


def watch(name, namespace, deadline_s, watch_after_s, with_scale):
    started = time.monotonic()
    state, finished_at = "running", None
    while True:
        elapsed = int(time.monotonic() - started)
        if state == "running":
            state = job_state(name, namespace)
            if state != "running":
                finished_at = time.monotonic()
        if with_scale:
            try:
                print(f"t+{elapsed:4d}s job {state:9s} {scale_line(namespace)}", flush=True)
            except RuntimeError as exc:
                print(f"t+{elapsed:4d}s job {state:9s} scale unavailable: {exc}", flush=True)
        if state != "running" and (not with_scale or time.monotonic() - finished_at >= watch_after_s):
            return state
        if state == "running" and elapsed > deadline_s + 60:  # keep watching the HPA after the Job ends
            return "failed"
        time.sleep(WATCH_EVERY_S if with_scale else 5)


def score_result(log: str) -> dict | None:
    """The CLI prints one JSON line; the container runtime splits lines over 16 KiB, so rejoin from its start."""
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith('{"schema_version"'):
            continue
        text = line
        for nxt in [None, *lines[i + 1 :]]:
            if nxt is not None:
                text += nxt
            try:
                return json.loads(text)
            except ValueError:
                continue
    return None


def report_score(log: str, result_file: Path) -> None:
    """Print a short summary (counts, cohort, model, top 5) and save the full priority list."""
    result = score_result(log)
    if result is None:
        print("score result: no JSON result in the log")
        return
    result_file.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    summary = {
        k: result.get(k)
        for k in ("schema_version", "as_of", "window_start", "cohort", "model_version", "scored", "k")
    }
    print("score result:", json.dumps(summary))
    for row in result.get("top", [])[:5]:
        print("score top:", json.dumps(row))
    print(f"score full list: {result_file} ({len(result.get('top', []))} rows)")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["load", "score"])
    parser.add_argument("--env", choices=["staging", "prod"], required=True)
    parser.add_argument("--build", type=Path, required=True, help="build.json of build-own-image")
    parser.add_argument("--image-repo", default=os.environ.get("CI_REGISTRY_IMAGE", "") + "/app")
    parser.add_argument("--rps", type=int, default=10)
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument(
        "--watch-after", type=int, default=300, help="seconds to keep watching the HPA after the load"
    )
    parser.add_argument(
        "--as-of", default="", help="score: company clock with offset; default the pod's clock"
    )
    parser.add_argument("--window-hours", type=int, default=24)
    parser.add_argument("--result-file", type=Path, default=Path("score-result.json"))
    args = parser.parse_args(argv)
    team = os.environ.get("TEAM")
    if not team:
        print("error: TEAM is not set")
        return 2
    if not 1 <= args.rps <= 100 or not 1 <= args.seconds <= 600 or not 1 <= args.window_hours <= 24 * 366:
        print("error: rps 1..100, seconds 1..600, window-hours 1..8784")
        return 2
    namespace = f"{team}-{args.env}"
    # One name per CI job: a retried job must not re-apply the finished Job (ttl 24h) and report its old result.
    suffix = os.environ.get("CI_JOB_ID") or os.environ.get("CI_PIPELINE_ID") or int(time.time())
    name = f"promiseops-{args.mode}-{suffix}"
    try:
        if not IMAGE_REPO_RE.fullmatch(args.image_repo):
            raise ValueError(f"image repository must be host/path, got {args.image_repo!r}")
        image = f"{args.image_repo}@{read_digest(args.build)}"
        if args.mode == "load":
            deadline = args.seconds + 240
            spec = manifests(
                name,
                namespace,
                image,
                deadline_s=deadline,
                files={
                    "load.py": Path("acceptance/load.py").read_text(encoding="utf-8"),
                    "run_load.py": RUN_LOAD,
                },
                command=["python", "/job/run_load.py"],
                env={"TARGET_URL": SERVICE_URL, "LOAD_RPS": str(args.rps), "LOAD_SECONDS": str(args.seconds)},
                resources={
                    "requests": {"cpu": "100m", "memory": "128Mi"},
                    "limits": {"cpu": "500m", "memory": "256Mi"},
                },
            )
        else:
            deadline = 900
            command = ["promiseops", "score", "--window-hours", str(args.window_hours)]
            if args.as_of:
                command += ["--as-of", args.as_of]
            spec = manifests(
                name,
                namespace,
                image,
                deadline_s=deadline,
                files=None,
                command=command,
                env={},
                resources={
                    "requests": {"cpu": "250m", "memory": "512Mi"},
                    "limits": {"cpu": "750m", "memory": "768Mi"},
                },
            )
        run(["kubectl", "apply", "-f", "-"], stdin=json.dumps(spec))
        print(f"{args.mode} job {namespace}/{name} on {image}", flush=True)
        state = watch(name, namespace, deadline, args.watch_after, with_scale=args.mode == "load")
        try:
            if args.mode == "load":
                for line in (
                    run(["kubectl", "logs", f"job/{name}", "-n", namespace, "--tail=3"]).strip().splitlines()
                ):
                    print(f"load result: {line[:4000]}")
            else:
                report_score(run(["kubectl", "logs", f"job/{name}", "-n", namespace]), args.result_file)
        except RuntimeError as exc:
            print(f"{args.mode} log unavailable: {exc}")
        if state != "succeeded":
            explain(name, namespace)
        if args.mode == "load":
            run(["kubectl", "delete", "configmap", name, "-n", namespace, "--ignore-not-found"])
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"{args.mode} {'passed' if state == 'succeeded' else 'FAILED'}")
    return 0 if state == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
