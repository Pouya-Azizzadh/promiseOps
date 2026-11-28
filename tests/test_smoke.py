"""ci/smoke.py with a fake kubectl: the Job it applies, success, failure and the CI-side guards."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "smoke.py"
DIGEST = "sha256:" + "1" * 64

FAKE_KUBECTL = r"""#!/usr/bin/env bash
echo "kubectl $*" >> "$FAKE_DIR/calls.log"
case "$1" in
  apply) cat > "$FAKE_DIR/applied.json";;
  get)
    if [ "$2" = "events" ]; then echo "Job/promiseops-smoke-77 FailedCreate: exceeded quota"
    elif [[ "$*" == *reason* ]]; then echo "DeadlineExceeded: Job was active longer than specified deadline"
    else cat "$FAKE_DIR/status"; fi;;
  logs) echo "Live API contract passed.";;
  delete) ;;
  *) exit 1;;
esac
"""


@pytest.fixture
def cli(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "kubectl").write_text(FAKE_KUBECTL)
    (fake / "kubectl").chmod(0o755)
    build = tmp_path / "build.json"
    build.write_text(json.dumps({"containerimage.digest": DIGEST}))

    def run(*args, status="1,,", team="g01", build_file=build, extra_env=None):
        (fake / "status").write_text(status)
        env = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "FAKE_DIR": str(fake),
            "CI_PIPELINE_ID": "77",
            "CI_REGISTRY_IMAGE": "registry.example/g01/promiseops",
            **({"TEAM": team} if team else {}),
            **(extra_env or {}),
        }
        cmd = [sys.executable, str(SCRIPT), "--env", "staging", "--build", str(build_file), *args]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=60, check=False)
        applied = fake / "applied.json"
        return res, json.loads(applied.read_text()) if applied.exists() else None

    return run


def test_success_applies_a_bounded_non_root_job_on_the_deployed_digest(cli):
    res, applied = cli()
    assert res.returncode == 0, res.stdout
    assert "smoke passed" in res.stdout and "Live API contract passed." in res.stdout
    config, job = applied["items"]
    assert config["metadata"] == job["metadata"]
    assert job["metadata"]["namespace"] == "g01-staging" and job["metadata"]["name"] == "promiseops-smoke-77"
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert container["image"] == f"registry.example/g01/promiseops/app@{DIGEST}"
    assert container["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]
    assert pod["securityContext"]["runAsNonRoot"] is True and job["spec"]["backoffLimit"] == 0
    assert pod["automountServiceAccountToken"] is False  # staff admission policy promiseops-pods
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    assert "live_api.py" in config["data"] and "run_smoke.py" in config["data"]


def test_each_ci_job_gets_its_own_smoke_job_so_a_second_smoke_in_a_pipeline_really_runs(cli):
    res, applied = cli(extra_env={"CI_JOB_ID": "901"})
    assert res.returncode == 0, res.stdout
    assert applied["items"][1]["metadata"]["name"] == "promiseops-smoke-901"


def test_public_flag_adds_the_public_url_per_environment(cli):
    res, applied = cli("--public")
    assert res.returncode == 0, res.stdout
    env = applied["items"][1]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert env == [
        {"name": "SMOKE_URL", "value": "http://promiseops-api"},
        {"name": "SMOKE_PUBLIC_URL", "value": "https://g01-staging.mlops.qbootcamp.ir"},
    ]
    assert applied["items"][1]["spec"]["template"]["spec"]["automountServiceAccountToken"] is False
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        import smoke

        job = smoke.manifests("n", "g01-prod", "img", "x", "https://g01-prod.mlops.qbootcamp.ir")["items"][1]
    finally:
        sys.path.pop(0)
    env = job["spec"]["template"]["spec"]["containers"][0]["env"]
    assert env[1] == {"name": "SMOKE_PUBLIC_URL", "value": "https://g01-prod.mlops.qbootcamp.ir"}


def test_run_smoke_script_compiles():
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        import smoke

        compile(smoke.RUN_SMOKE, "run_smoke.py", "exec")
    finally:
        sys.path.pop(0)


def test_failed_job_fails_the_ci_job_and_says_why(cli):
    res, _ = cli(status=",1,")
    assert res.returncode == 1 and "smoke FAILED" in res.stdout
    assert "smoke job condition: DeadlineExceeded" in res.stdout
    assert "smoke event: Job/promiseops-smoke-77 FailedCreate: exceeded quota" in res.stdout


def test_job_whose_pod_never_starts_fails_without_waiting_for_the_deadline(cli):
    res, _ = cli(status="0,0,True")
    assert res.returncode == 1 and "smoke FAILED" in res.stdout


def test_team_and_digest_are_required(cli, tmp_path):
    res, applied = cli(team=None)
    assert res.returncode == 2 and applied is None
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"containerimage.digest": "latest"}))
    res, applied = cli(build_file=bad)
    assert res.returncode == 1 and "64 lowercase hex" in res.stdout and applied is None


def test_secrets_reach_the_pod_only_by_reference(cli):
    _, applied = cli()
    container = applied["items"][1]["spec"]["template"]["spec"]["containers"][0]
    assert container["env"] == [{"name": "SMOKE_URL", "value": "http://promiseops-api"}]
    assert container["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]


FAKE_SQLALCHEMY = """
class _Result:
    def scalar(self):
        return "o-1"


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return _Result()


class _Engine:
    def connect(self):
        return _Conn()

    def dispose(self):
        pass


def create_engine(url):
    return _Engine()


def text(sql):
    return sql
"""

FAKE_HTTPX = """
import os


class TransportError(Exception):
    pass


class ConnectError(TransportError):
    pass


def get(url, timeout=None):
    if os.environ.get("FAKE_PUBLIC") == "unreachable":
        raise ConnectError("no route")
"""

FAKE_LIVE_API = """
import os, sys
url = sys.argv[sys.argv.index("--url") + 1]
with open(os.environ["FAKE_DIR"] + "/urls.log", "a") as fh:
    fh.write(url + "\\n")
if "mlops.qbootcamp.ir" in url and os.environ.get("FAKE_PUBLIC") == "broken":
    raise AssertionError("401 expected")
print("Live API contract passed.")
"""


@pytest.fixture
def pod(tmp_path):
    """RUN_SMOKE as the Job's container would run it, with the database, httpx and live_api.py faked."""
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        import smoke

        source = smoke.RUN_SMOKE
    finally:
        sys.path.pop(0)
    libs = tmp_path / "libs"
    for rel, body in {
        "sqlalchemy.py": FAKE_SQLALCHEMY,
        "httpx.py": FAKE_HTTPX,
        "promiseops/__init__.py": "",
        "promiseops/db.py": "def normalize_database_url(url):\n    return url\n",
    }.items():
        (libs / rel).parent.mkdir(parents=True, exist_ok=True)
        (libs / rel).write_text(body)
    live = tmp_path / "live_api.py"
    live.write_text(FAKE_LIVE_API)
    script = tmp_path / "run_smoke.py"
    script.write_text(source.replace("/smoke/live_api.py", str(live)))

    def run(public=True, **env):
        base = {
            "PATH": "/usr/bin:/bin",
            "PYTHONPATH": str(libs),
            "FAKE_DIR": str(tmp_path),
            "PROMISEOPS_DATABASE_URL": "postgresql://x",
            "SMOKE_URL": "http://promiseops-api",
        }
        if public:
            base["SMOKE_PUBLIC_URL"] = "https://g01-staging.mlops.qbootcamp.ir"
        res = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            env={**base, **env},
            timeout=60,
            check=False,
        )
        urls = (tmp_path / "urls.log").read_text().split() if (tmp_path / "urls.log").exists() else []
        return res, urls

    return run


def test_pod_script_passes_when_the_internal_and_public_contracts_pass(pod):
    res, urls = pod()
    assert res.returncode == 0, res.stdout + res.stderr
    assert urls == ["http://promiseops-api", "https://g01-staging.mlops.qbootcamp.ir"]
    lines = res.stdout.splitlines()
    assert "smoke: internal contract passed" in lines and lines[-1] == "smoke: public contract passed"


def test_pod_script_does_not_fail_when_the_public_host_is_unreachable(pod):
    res, urls = pod(FAKE_PUBLIC="unreachable")
    assert res.returncode == 0, res.stdout + res.stderr
    assert urls == ["http://promiseops-api"]
    assert "smoke: internal contract passed" in res.stdout
    assert res.stdout.splitlines()[-1] == "smoke: public host not reachable from the namespace: ConnectError"


def test_pod_script_fails_when_the_public_host_answers_but_breaks_the_contract(pod):
    res, urls = pod(FAKE_PUBLIC="broken")
    assert res.returncode == 1
    assert urls == ["http://promiseops-api", "https://g01-staging.mlops.qbootcamp.ir"]
    assert "smoke: internal contract passed" in res.stdout
    assert res.stdout.splitlines()[-1] == "smoke: public contract FAILED"


def test_pod_script_without_a_public_url_checks_only_the_service(pod):
    res, urls = pod(public=False)
    assert res.returncode == 0, res.stdout + res.stderr
    assert urls == ["http://promiseops-api"]
