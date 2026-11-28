"""Static checks of .gitlab-ci.yml: it parses, and the manual operations jobs do what the runbook says."""

import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CI = yaml.safe_load((ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))


def test_rollback_runs_the_prod_smoke_on_the_digest_it_just_deployed():
    job = CI["rollback-prod"]
    deploy = next(i for i, line in enumerate(job["script"]) if "ci/deploy.py --env prod --rollback" in line)
    smoke = next(
        i for i, line in enumerate(job["script"]) if "ci/smoke.py --env prod --build deployed.json" in line
    )
    assert deploy < smoke
    assert "deployed.json" in job["artifacts"]["paths"]


def test_drill_job_keeps_its_evidence_files_even_when_it_fails():
    job = CI["drill-prod"]
    assert job["artifacts"]["when"] == "always"
    assert {"replay.json", "score-result.json"} <= set(job["artifacts"]["paths"])
    assert {"DRILL", "REPLAY_REQUEST_ID", "REPLAY_EXPECT"} <= set(job["variables"])
    assert job["rules"][0]["when"] == "manual" and job["resource_group"] == "production"


def test_inspect_is_manual_and_read_only():
    job = CI["inspect-own-namespaces"]
    assert job["rules"][0]["when"] == "manual" and job["allow_failure"] is True
    script = "\n".join(job["script"])
    for verb in ("apply", "delete", "create", "patch", "scale", "rollback", "upgrade", "install"):
        assert f"kubectl {verb}" not in script and f"helm {verb}" not in script


FAKE = r"""#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$FAKE_DIR/calls.log"
[[ "$*" == *events* || "$*" == *"helm history"* || "$1" == history ]] && { echo "forbidden" >&2; exit 1; }
echo ok
"""


def test_inspect_prints_everything_even_when_single_commands_are_refused(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name in ("kubectl", "helm"):
        (fake / name).write_text(FAKE)
        (fake / name).chmod(0o755)
    script = "set -e\n" + "\n".join(CI["inspect-own-namespaces"]["script"])
    env = {"PATH": f"{fake}:/usr/bin:/bin", "FAKE_DIR": str(fake), "TEAM": "g01"}
    res = subprocess.run(
        ["sh", "-ec", script], capture_output=True, text=True, env=env, timeout=30, check=False
    )
    assert res.returncode == 0, res.stderr
    calls = (fake / "calls.log").read_text()
    for ns in ("g01-staging", "g01-prod"):
        assert f"kubectl get deploy,rs,pods,svc,hpa,cronjob,job -n {ns} -o wide" in calls
        assert f"kubectl get events -n {ns} --sort-by=.lastTimestamp" in calls
        assert f"helm history promiseops -n {ns}" in calls
    assert "kubectl get pods,jobs -n g01-jobs -o wide" in calls
    assert "kubectl get events -n g01-jobs --sort-by=.lastTimestamp" in calls


@pytest.mark.parametrize("name", ["rollback-prod", "drill-prod", "inspect-own-namespaces"])
def test_manual_jobs_never_run_on_unprotected_refs(name):
    assert 'CI_COMMIT_REF_PROTECTED == "true"' in CI[name]["rules"][0]["if"]


def test_replay_request_id_defaults_to_the_expected_body():
    # A non-empty CI default would override the request id carried in REPLAY_EXPECT and replay a different request.
    assert CI["drill-prod"]["variables"]["REPLAY_REQUEST_ID"] == ""
