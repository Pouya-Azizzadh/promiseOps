"""Run acceptance/live_api.py inside the namespace as a Job, so CI needs neither the API key nor the database.

  python ci/smoke.py --env staging --build build.json [--public]

The Job uses the deployed app image (same digest), reads PROMISEOPS_API_KEY and PROMISEOPS_DATABASE_URL from the
staff secret runtime-config, picks the newest released order and calls the Service. CI only sees the Job's status
and its last log line; no secret passes through CI.

With --public the Job runs the contract a second time against https://<team>-<env>.mlops.qbootcamp.ir. A public host
the pod cannot connect to is reported and skipped; one that answers but breaks the contract fails the Job.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
IMAGE_REPO_RE = re.compile(r"[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+")
SERVICE_URL = "http://promiseops-api"  # Service of Helm release "promiseops", port 80
PUBLIC_HOST = "{team}-{env}.mlops.qbootcamp.ir"
POLL_S = 5
TIMEOUT_S = 300
CMD_TIMEOUT_S = 60

# Runs in the pod: newest order released by now, then the staff contract smoke check against the Service and, when
# SMOKE_PUBLIC_URL is set, against the public host.
RUN_SMOKE = """
import os, subprocess, sys
from datetime import UTC, datetime
from sqlalchemy import create_engine, text
from promiseops.db import normalize_database_url

as_of = os.environ.get("PROMISEOPS_AS_OF") or datetime.now(UTC).isoformat()
engine = create_engine(normalize_database_url(os.environ["PROMISEOPS_DATABASE_URL"]))
with engine.connect() as conn:
    order_id = conn.execute(
        text("SELECT order_id FROM orders WHERE approved_at <= :as_of ORDER BY approved_at DESC, order_id LIMIT 1"),
        {"as_of": as_of},
    ).scalar()
engine.dispose()
if order_id is None:
    print("smoke: no released order in the database")
    sys.exit(1)


def contract(url):
    return subprocess.call([sys.executable, "/smoke/live_api.py", "--url", url, "--order-id", order_id])


if contract(os.environ["SMOKE_URL"]) != 0:
    print("smoke: internal contract FAILED", flush=True)
    sys.exit(1)
print("smoke: internal contract passed", flush=True)
public = os.environ.get("SMOKE_PUBLIC_URL")
if public:
    import httpx

    try:
        httpx.get(public + "/healthz", timeout=10)
    except httpx.TransportError as exc:
        print(f"smoke: public host not reachable from the namespace: {type(exc).__name__}", flush=True)
        sys.exit(0)
    if contract(public) != 0:
        print("smoke: public contract FAILED", flush=True)
        sys.exit(1)
    print("smoke: public contract passed", flush=True)
"""


def run(args: list[str], stdin: str | None = None) -> str:
    proc = subprocess.run(
        args, input=stdin, capture_output=True, text=True, timeout=CMD_TIMEOUT_S, check=False
    )
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        raise RuntimeError(f"{args[0]} {args[1]} failed: {lines[-1] if lines else 'no stderr'}")
    return proc.stdout


def read_digest(path: Path) -> str:
    try:
        digest = str(json.loads(path.read_text(encoding="utf-8"))["containerimage.digest"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read containerimage.digest from {path}") from exc
    if not DIGEST_RE.fullmatch(digest):
        raise ValueError("digest must be sha256: followed by 64 lowercase hex characters")
    return digest


def manifests(name: str, namespace: str, image: str, live_api: str, public_url: str = "") -> dict:
    """ConfigMap with the two scripts and a bounded, non-root Job that runs them."""
    labels = {"app.kubernetes.io/name": "promiseops-smoke"}
    config = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": name, "namespace": namespace, "labels": labels},
        "data": {"live_api.py": live_api, "run_smoke.py": RUN_SMOKE},
    }
    container = {
        "name": "smoke",
        "image": image,
        "command": ["python", "/smoke/run_smoke.py"],
        "envFrom": [{"secretRef": {"name": "runtime-config"}}],
        "env": [
            {"name": "SMOKE_URL", "value": SERVICE_URL},
            *([{"name": "SMOKE_PUBLIC_URL", "value": public_url}] if public_url else []),
        ],
        "volumeMounts": [{"name": "smoke", "mountPath": "/smoke", "readOnly": True}],
        "resources": {
            # Small enough to fit next to the API pod in the staging quota.
            "requests": {"cpu": "50m", "memory": "128Mi"},
            "limits": {"cpu": "200m", "memory": "224Mi"},
        },
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "capabilities": {"drop": ["ALL"]},
        },
    }
    job = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": namespace, "labels": labels},
        "spec": {
            "backoffLimit": 0,
            "activeDeadlineSeconds": TIMEOUT_S,
            "ttlSecondsAfterFinished": 3600,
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
                    "volumes": [{"name": "smoke", "configMap": {"name": name}}],
                },
            },
        },
    }
    return {"apiVersion": "v1", "kind": "List", "items": [config, job]}


FAILED_CONDITION = '{.status.conditions[?(@.type=="Failed")]'


def wait(name: str, namespace: str) -> bool:
    """True once the Job succeeded; False when it failed (pods failed, or the Job itself, e.g. no pod ever started)."""
    deadline = time.monotonic() + TIMEOUT_S + 30
    path = "jsonpath={.status.succeeded},{.status.failed}," + FAILED_CONDITION + ".status}"
    while time.monotonic() < deadline:
        fields = run(["kubectl", "get", "job", name, "-n", namespace, "-o", path]).split(",")
        succeeded, failed, condition = (fields + ["", "", ""])[:3]
        if succeeded.strip() not in ("", "0"):
            return True
        if failed.strip() not in ("", "0") or condition.strip() == "True":
            return False
        time.sleep(POLL_S)
    return False


def explain(name: str, namespace: str) -> None:
    """Print why the Job failed: its Failed condition and the recent events of the Job and its pods."""
    try:
        path = "jsonpath=" + FAILED_CONDITION + ".reason}: " + FAILED_CONDITION + ".message}"
        print(
            "smoke job condition:", run(["kubectl", "get", "job", name, "-n", namespace, "-o", path]).strip()
        )
        line = '{.involvedObject.kind}/{.involvedObject.name} {.reason}: {.message}{"\\n"}'
        events = run(
            ["kubectl", "get", "events", "-n", namespace, "-o", "jsonpath={range .items[*]}" + line + "{end}"]
        )
        for event in [e for e in events.splitlines() if name in e][-6:]:
            print("smoke event:", event[:300])
    except RuntimeError as exc:
        print(f"smoke diagnostics unavailable: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", choices=["staging", "prod"], required=True)
    parser.add_argument("--build", type=Path, required=True, help="build.json of build-own-image")
    parser.add_argument("--image-repo", default=os.environ.get("CI_REGISTRY_IMAGE", "") + "/app")
    parser.add_argument(
        "--public", action="store_true", help="also check the public host of this environment"
    )
    args = parser.parse_args(argv)
    team = os.environ.get("TEAM")
    if not team:
        print("error: TEAM is not set")
        return 2
    namespace = f"{team}-{args.env}"
    # One name per CI job: a second smoke in the same pipeline (rollback, drill) must not reuse a finished Job.
    name = f"promiseops-smoke-{os.environ.get('CI_JOB_ID') or os.environ.get('CI_PIPELINE_ID') or int(time.time())}"
    try:
        if not IMAGE_REPO_RE.fullmatch(args.image_repo):
            raise ValueError(f"image repository must be host/path, got {args.image_repo!r}")
        image = f"{args.image_repo}@{read_digest(args.build)}"
        live_api = Path("acceptance/live_api.py").read_text(encoding="utf-8")
        public_url = "https://" + PUBLIC_HOST.format(team=team, env=args.env) if args.public else ""
        spec = manifests(name, namespace, image, live_api, public_url)
        run(["kubectl", "apply", "-f", "-"], stdin=json.dumps(spec))
        print(f"smoke job {namespace}/{name} on {image}")
        passed = wait(name, namespace)
        try:  # best effort: the last line says which contract passed or failed, or is the failing assertion
            lines = run(["kubectl", "logs", f"job/{name}", "-n", namespace, "--tail=5"]).strip().splitlines()
            print("smoke log:", lines[-1] if lines else "(empty)")
        except RuntimeError as exc:
            print(f"smoke log unavailable: {exc}")
        if not passed:
            explain(name, namespace)
        run(["kubectl", "delete", "configmap", name, "-n", namespace, "--ignore-not-found"])
    except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}")
        return 1
    print("smoke passed" if passed else "smoke FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
