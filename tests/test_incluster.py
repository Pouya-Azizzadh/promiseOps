"""ci/incluster.py with a fake kubectl: load and score Jobs, the HPA timeline and failure reporting."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "incluster.py"
DIGEST = "sha256:" + "2" * 64

FAKE_KUBECTL = r"""#!/usr/bin/env bash
echo "kubectl $*" >> "$FAKE_DIR/calls.log"
case "$1" in
  apply) cat > "$FAKE_DIR/applied.json";;
  get)
    if [ "$2" = "hpa" ]; then echo "3,3,104"
    elif [ "$2" = "deployment" ]; then echo "3"
    elif [ "$2" = "events" ]; then echo "Job/x FailedCreate: exceeded quota"
    elif [[ "$*" == *reason* ]]; then echo "DeadlineExceeded: too long"
    else cat "$FAKE_DIR/status"; fi;;
  logs)
    if [[ "$*" == *tail* ]]; then echo '{"requests": 1800, "p95_seconds": 0.02, "passed": true}'
    else echo '{"level": "INFO", "msg": "scoring"}'; printf '%s\n' '{"schema_version": "1.0", "scored": 12, "k": 2, "top": [{"rank": 1, "or' 'der_id": "a", "risk_probability": 0.9}, {"rank": 2, "order_id": "b", "risk_probability": 0.8}]}'; fi;;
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

    def run(*args, status="1,,", extra_env=None):
        (fake / "status").write_text(status)
        env = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "FAKE_DIR": str(fake),
            "TEAM": "g01",
            "CI_PIPELINE_ID": "9",
            "CI_REGISTRY_IMAGE": "registry.example/g01/promiseops",
            **(extra_env or {}),
        }
        cmd = [sys.executable, str(SCRIPT), *args, "--env", "prod", "--build", str(build)]
        if args and args[0] == "score":
            cmd += ["--result-file", str(tmp_path / "score-result.json")]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=60, check=False)
        applied = fake / "applied.json"
        return res, json.loads(applied.read_text()) if applied.exists() else None

    return run


def test_load_job_reports_result_and_hpa_timeline(cli):
    res, applied = cli("load", "--rps", "50", "--seconds", "150", "--watch-after", "0")
    assert res.returncode == 0, res.stdout
    assert "hpa 3/3 cpu 104% ready 3" in res.stdout and '"passed": true' in res.stdout
    config, job = applied["items"]
    assert {"load.py", "run_load.py"} <= set(config["data"])
    container = job["spec"]["template"]["spec"]["containers"][0]
    assert container["image"] == f"registry.example/g01/promiseops/app@{DIGEST}"
    assert {"name": "LOAD_RPS", "value": "50"} in container["env"]
    assert container["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]
    assert job["metadata"]["namespace"] == "g01-prod" and job["spec"]["activeDeadlineSeconds"] == 390
    assert job["spec"]["template"]["spec"]["automountServiceAccountToken"] is False


def test_score_job_runs_the_cli_with_the_replay_clock(cli):
    res, applied = cli("score", "--as-of", "2018-08-01T00:00:00-03:00", "--window-hours", "168")
    assert res.returncode == 0, res.stdout
    (job,) = applied["items"]
    command = job["spec"]["template"]["spec"]["containers"][0]["command"]
    assert command == ["promiseops", "score", "--window-hours", "168", "--as-of", "2018-08-01T00:00:00-03:00"]


def test_failed_job_fails_and_explains(cli):
    res, _ = cli("score", status="0,0,True")
    assert res.returncode == 1 and "score FAILED" in res.stdout and "DeadlineExceeded" in res.stdout


@pytest.mark.parametrize("args", [["load", "--rps", "0"], ["load", "--seconds", "601"]])
def test_limits_of_the_staff_load_script_are_enforced(cli, args):
    res, applied = cli(*args)
    assert res.returncode == 2 and applied is None


def test_run_load_script_compiles():
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        import incluster

        compile(incluster.RUN_LOAD, "run_load.py", "exec")
    finally:
        sys.path.pop(0)


def test_score_rejoins_a_split_json_line_and_saves_the_full_list(cli, tmp_path):
    res, _ = cli("score", "--as-of", "2018-06-29T23:59:59-03:00", "--window-hours", "720")
    assert res.returncode == 0, res.stdout
    assert '"scored": 12' in res.stdout and '"k": 2' in res.stdout
    assert 'score top: {"rank": 1, "order_id": "a"' in res.stdout
    saved = json.loads((tmp_path / "score-result.json").read_text())
    assert [row["order_id"] for row in saved["top"]] == ["a", "b"]


@pytest.mark.parametrize("mode", ["load", "score"])
def test_job_name_follows_the_ci_job_so_a_retry_runs_again(cli, mode):
    res, applied = cli(mode, "--watch-after", "0")
    assert res.returncode == 0, res.stdout
    assert applied["items"][-1]["metadata"]["name"] == f"promiseops-{mode}-9"
    res, applied = cli(mode, "--watch-after", "0", extra_env={"CI_JOB_ID": "412"})
    assert res.returncode == 0, res.stdout
    assert applied["items"][-1]["metadata"]["name"] == f"promiseops-{mode}-412"
