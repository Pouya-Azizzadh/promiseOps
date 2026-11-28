"""ci/drill.py with fake kubectl and helm: pod drills, failed rollout, MLflow down, version replay, cronjob run."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "drill.py"
SMOKE = ROOT / "ci"
DIGEST = "sha256:" + "1" * 64
IMAGE = f"registry.example/g01/promiseops/app@{DIGEST}"

FAKE_KUBECTL = r"""#!/usr/bin/env bash
echo "kubectl $*" >> "$FAKE_DIR/calls.log"
case "$1 $2" in
  "get deployment")
    if [[ "$*" == *"containers[0].image"* ]]; then printf '%s' "$(cat "$FAKE_DIR/image")"
    elif [[ "$*" == *"env[?"* ]]; then
      name=$(echo "$*" | sed -n 's/.*@.name=="\([A-Z_]*\)".*/\1/p')
      [ -f "$FAKE_DIR/env-$name" ] && printf '%s' "$(cat "$FAKE_DIR/env-$name")"
      exit 0
    else echo "$(cat "$FAKE_DIR/ready"),2"; fi;;
  "get pods") if [ -f "$FAKE_DIR/deleted" ]; then echo "api-c api-d"; else echo "api-a api-b"; fi;;
  "get job") cat "$FAKE_DIR/status";;
  "get events") echo "Job/x FailedCreate: exceeded quota";;
  "get secrets") echo "sh.helm.release.v1.promiseops.v1 1";;
  "delete secret") ;;
  "delete pod") touch "$FAKE_DIR/deleted";;
  "delete configmap") ;;
  "apply -f") cat > "$FAKE_DIR/applied.json";;
  "create job") echo "job.batch/$4 created";;
  "logs job/"*) cat "$FAKE_DIR/log";;
  *) exit 1;;
esac
"""

# History is scripted by the test: on-upgrade-history.json / on-rollback-history.json replace history.json when
# Helm "runs"; upgrade-rc and rollback-rc are the exit codes. A successful upgrade sets the env var it was given.
FAKE_HELM = r"""#!/usr/bin/env bash
echo "helm $*" >> "$FAKE_DIR/calls.log"
case "$1" in
  history) cat "$FAKE_DIR/history.json";;
  upgrade)
    sleep 1.2
    [ -f "$FAKE_DIR/on-upgrade-history.json" ] && cp "$FAKE_DIR/on-upgrade-history.json" "$FAKE_DIR/history.json"
    [ -f "$FAKE_DIR/image-after" ] && cp "$FAKE_DIR/image-after" "$FAKE_DIR/image"
    [ -f "$FAKE_DIR/ready-after" ] && cp "$FAKE_DIR/ready-after" "$FAKE_DIR/ready"
    rc=$(cat "$FAKE_DIR/upgrade-rc")
    if [ "$rc" = 0 ]; then
      name=$(echo "$*" | sed -n 's/.*"name":"\([A-Z_]*\)".*/\1/p')
      value=$(echo "$*" | sed -n 's/.*"value":"\([^"]*\)".*/\1/p')
      printf '%s' "$value" > "$FAKE_DIR/env-$name"
      echo "STATUS: deployed"
    else
      echo "Error: UPGRADE FAILED: release promiseops failed, and has been rolled back due to atomic being set" >&2
    fi
    exit "$rc";;
  rollback)
    [ -f "$FAKE_DIR/on-rollback-history.json" ] && cp "$FAKE_DIR/on-rollback-history.json" "$FAKE_DIR/history.json"
    rm -f "$FAKE_DIR"/env-*
    rc=$(cat "$FAKE_DIR/rollback-rc")
    [ "$rc" = 0 ] && echo "Rollback was a success! Happy Helming!" || echo "Error: rollback failed" >&2
    exit "$rc";;
  *) exit 1;;
esac
"""


def entry(revision, status, description):
    return {"revision": revision, "status": status, "description": description}


# failed-rollout: Helm marks revision 2 failed and rolls back to 1 by itself (revision 3).
ATOMIC_ROLLBACK = [
    entry(1, "superseded", "Install complete"),
    entry(2, "failed", 'Upgrade "promiseops" failed: context deadline exceeded'),
    entry(3, "deployed", "Rollback to 1"),
]
UPGRADED = [entry(1, "superseded", "Install complete"), entry(2, "deployed", "Upgrade complete")]
ROLLED_BACK = [
    *UPGRADED[:1],
    entry(2, "superseded", "Upgrade complete"),
    entry(3, "deployed", "Rollback to 1"),
]


@pytest.fixture
def cli(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name, body in (("kubectl", FAKE_KUBECTL), ("helm", FAKE_HELM)):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    (fake / "history.json").write_text(json.dumps([entry(1, "deployed", "Install complete")]))
    (fake / "image").write_text(IMAGE)
    (fake / "status").write_text("1,,")
    (fake / "log").write_text("Live API contract passed.\n")
    (fake / "upgrade-rc").write_text("0")
    (fake / "rollback-rc").write_text("0")

    def run(*args, ready="2", env=None):
        (fake / "ready").write_text(ready)
        full = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "FAKE_DIR": str(fake),
            "TEAM": "g01",
            "CI_JOB_ID": "5",
            "CI_REGISTRY_IMAGE": "registry.example/g01/promiseops",
            **(env or {}),
        }
        cmd = [sys.executable, str(SCRIPT), "--env", "prod", "--poll", "1", *args]
        res = subprocess.run(cmd, capture_output=True, text=True, env=full, cwd=ROOT, timeout=90, check=False)
        log = fake / "calls.log"
        return res, log.read_text() if log.exists() else ""

    def history(on_upgrade=None, on_rollback=None, upgrade_rc=0, rollback_rc=0):
        if on_upgrade is not None:
            (fake / "on-upgrade-history.json").write_text(json.dumps(on_upgrade))
        if on_rollback is not None:
            (fake / "on-rollback-history.json").write_text(json.dumps(on_rollback))
        (fake / "upgrade-rc").write_text(str(upgrade_rc))
        (fake / "rollback-rc").write_text(str(rollback_rc))

    def applied():
        path = fake / "applied.json"
        return json.loads(path.read_text()) if path.exists() else None

    run.fake = fake
    run.script = history
    run.applied = applied
    run.tmp = tmp_path
    return run


# --- pod drills ---------------------------------------------------------------------------------------------------


def test_delete_one_pod_deletes_only_the_first_api_pod_and_waits_for_recovery(cli):
    res, calls = cli("--action", "delete-one-pod")
    assert res.returncode == 0, res.stdout
    assert "kubectl delete pod api-a -n g01-prod --wait=false" in calls
    assert "-l app.kubernetes.io/component=api" in calls
    assert "recovered" in res.stdout


def test_delete_all_pods_deletes_every_api_pod(cli):
    res, calls = cli("--action", "delete-all-pods")
    assert res.returncode == 0
    assert "kubectl delete pod api-a api-b -n g01-prod --wait=false" in calls


def test_not_recovered_in_time_fails(cli):
    res, _ = cli("--action", "delete-one-pod", "--watch", "6", ready="1")
    assert res.returncode == 1 and "NOT recovered" in res.stdout


def test_team_is_required(cli):
    res, calls = cli("--action", "failed-rollout", env={"TEAM": ""})
    assert res.returncode == 2 and calls == ""


# --- failed-rollout -----------------------------------------------------------------------------------------------


def test_failed_rollout_confirms_the_automatic_rollback(cli):
    cli.script(on_upgrade=ATOMIC_ROLLBACK, upgrade_rc=1)
    res, calls = cli("--action", "failed-rollout")
    assert res.returncode == 0, res.stdout
    assert (
        "helm upgrade promiseops deploy/chart/promiseops -n g01-prod --reuse-values --set-json "
        'api.extraEnv=[{"name":"PROMISEOPS_RELEASE_DIR","value":"/nonexistent"}] --atomic --wait --timeout 120s'
    ) in calls
    assert f"before: helm revision 1, digest {DIGEST}, ready 2/2" in res.stdout
    assert (
        "helm running ready 2/2" in res.stdout and "helm exited 1" in res.stdout
    )  # the timeline during the upgrade
    assert (
        "history: revision 2 failed" in res.stdout
        and "history: revision 3 deployed: Rollback to 1" in res.stdout
    )
    assert "ok   helm history shows the failed revision" in res.stdout
    assert "ok   helm history shows the automatic rollback to revision 1" in res.stdout
    assert f"ok   digest unchanged ({DIGEST})" in res.stdout
    assert "automatic recovery confirmed" in res.stdout
    assert "helm rollback" not in calls  # Helm did it; the drill must not


def test_failed_rollout_without_a_rollback_in_the_history_is_not_recovery(cli):
    cli.script(
        on_upgrade=[*UPGRADED[:1], entry(2, "failed", "Upgrade failed")],
        on_rollback=ROLLED_BACK,
        upgrade_rc=1,
    )
    res, calls = cli("--action", "failed-rollout")
    assert res.returncode == 1
    assert (
        "FAIL helm history shows the automatic rollback" in res.stdout
        and "recovery NOT confirmed" in res.stdout
    )
    assert "helm rollback promiseops 1 -n g01-prod --wait" in calls  # not left broken


def test_failed_rollout_that_succeeds_is_a_failed_drill_and_is_undone(cli):
    cli.script(on_upgrade=UPGRADED, on_rollback=ROLLED_BACK, upgrade_rc=0)
    res, calls = cli("--action", "failed-rollout")
    assert res.returncode == 1
    assert "FAIL helm upgrade succeeded (it must not)" in res.stdout
    assert "helm rollback promiseops 1 -n g01-prod" in calls


def test_failed_rollout_fails_when_the_digest_changed(cli):
    cli.script(on_upgrade=ATOMIC_ROLLBACK, upgrade_rc=1)
    (cli.fake / "image-after").write_text("registry.example/g01/promiseops/app@sha256:" + "2" * 64)
    res, _ = cli("--action", "failed-rollout")
    assert res.returncode == 1 and "FAIL digest unchanged" in res.stdout


def test_failed_rollout_fails_when_ready_replicas_do_not_come_back(cli):
    cli.script(on_upgrade=ATOMIC_ROLLBACK, upgrade_rc=1)
    (cli.fake / "ready-after").write_text("1")
    res, _ = cli("--action", "failed-rollout", "--watch", "2")
    assert res.returncode == 1 and "FAIL ready 1/2" in res.stdout and "recovery NOT confirmed" in res.stdout


def test_failed_rollout_does_not_start_when_the_deployment_is_not_ready(cli):
    cli.script(on_upgrade=ATOMIC_ROLLBACK, upgrade_rc=1)
    res, calls = cli("--action", "failed-rollout", ready="1")
    assert res.returncode == 1 and "drill not started" in res.stdout
    assert "upgrade" not in calls


# --- mlflow-down --------------------------------------------------------------------------------------------------


def test_mlflow_down_runs_the_smoke_with_mlflow_unreachable_then_restores(cli):
    cli.script(on_upgrade=UPGRADED, on_rollback=ROLLED_BACK)
    res, calls = cli("--action", "mlflow-down")
    assert res.returncode == 0, res.stdout
    assert (
        "helm upgrade promiseops deploy/chart/promiseops -n g01-prod --reuse-values --set-json "
        'api.extraEnv=[{"name":"MLFLOW_TRACKING_URI","value":"http://127.0.0.1:9"}] --atomic --wait --timeout 180s'
    ) in calls
    # the smoke Job ran on the digest the Deployment runs, with no token mount
    _config, job = cli.applied()["items"]
    spec = job["spec"]["template"]["spec"]
    assert spec["containers"][0]["image"] == IMAGE and spec["automountServiceAccountToken"] is False
    assert job["metadata"]["name"] == "promiseops-smoke-5"
    assert "contract smoke passed with MLflow unreachable (http://127.0.0.1:9)" in res.stdout
    assert calls.index("apply -f -") < calls.index("helm rollback promiseops 1 -n g01-prod --wait")
    assert f"ok   digest unchanged ({DIGEST})" in res.stdout and "ok   ready 2/2" in res.stdout


def test_mlflow_down_smoke_failure_fails_but_still_rolls_back(cli):
    cli.script(on_upgrade=UPGRADED, on_rollback=ROLLED_BACK)
    (cli.fake / "status").write_text("0,1,True")
    (cli.fake / "log").write_text("AssertionError: 503\n")
    res, calls = cli("--action", "mlflow-down")
    assert res.returncode == 1
    assert "smoke FAILED" in res.stdout and "contract smoke FAILED while MLflow was unreachable" in res.stdout
    assert "helm rollback promiseops 1 -n g01-prod --wait" in calls


def test_mlflow_down_when_helm_already_rolled_back_does_not_roll_back_again(cli):
    cli.script(on_upgrade=ATOMIC_ROLLBACK, upgrade_rc=1)
    res, calls = cli("--action", "mlflow-down")
    assert res.returncode == 1 and "failed (--atomic rolled it back)" in res.stdout
    assert "helm rollback" not in calls and "apply -f -" not in calls


def test_mlflow_down_fails_when_the_restore_fails(cli):
    cli.script(on_upgrade=UPGRADED, on_rollback=ROLLED_BACK, rollback_rc=1)
    res, _ = cli("--action", "mlflow-down")
    assert res.returncode == 1 and "restore failed" in res.stdout


# --- version-replay -----------------------------------------------------------------------------------------------

BODY = {"order_id": "o-1", "request_id": "drill-replay-1", "risk_probability": 0.42, "model_version": "lr-v3"}


def replay_log(body):
    return (
        "replay: POST /predict order_id=o-1 request_id=drill-replay-1\nreplay: status 200\nREPLAY_BODY "
        + json.dumps(body)
        + "\n"
    )


def test_version_replay_posts_the_fixed_request_id_from_a_job_and_saves_the_body(cli):
    (cli.fake / "log").write_text(replay_log(BODY))
    out = cli.tmp / "replay.json"
    res, calls = cli("--action", "version-replay", "--replay-file", str(out))
    assert res.returncode == 0, res.stdout
    assert json.loads(out.read_text()) == BODY
    assert "replay body: " in res.stdout and '"model_version": "lr-v3"' in res.stdout
    config, job = cli.applied()["items"]
    spec = job["spec"]["template"]["spec"]
    container = spec["containers"][0]
    assert spec["automountServiceAccountToken"] is False and container["image"] == IMAGE
    assert container["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]
    env = {e["name"]: e["value"] for e in container["env"]}
    assert env["REPLAY_REQUEST_ID"] == "drill-replay-1" and env["REPLAY_URL"] == "http://promiseops-api"
    assert env["REPLAY_ORDER_ID"] == ""
    assert "replay.py" in config["data"]
    assert "kubectl delete configmap promiseops-replay-5" in calls


def test_version_replay_expect_passes_for_an_identical_body_and_reuses_its_ids(cli):
    expected = cli.tmp / "before.json"
    expected.write_text(json.dumps({**BODY, "order_id": "o-9", "request_id": "r-9"}))
    (cli.fake / "log").write_text(replay_log({**BODY, "order_id": "o-9", "request_id": "r-9"}))
    res, _ = cli(
        "--action", "version-replay", "--expect", str(expected), "--replay-file", str(cli.tmp / "r.json")
    )
    assert res.returncode == 0, res.stdout
    env = {
        e["name"]: e["value"]
        for e in cli.applied()["items"][1]["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["REPLAY_REQUEST_ID"] == "r-9" and env["REPLAY_ORDER_ID"] == "o-9"
    assert "replay passed: identical" in res.stdout


def test_version_replay_expect_accepts_an_inline_json_object(cli):
    inline = json.dumps({**BODY, "order_id": "o-9", "request_id": "r-9"})
    (cli.fake / "log").write_text(replay_log({**BODY, "order_id": "o-9", "request_id": "r-9"}))
    res, _ = cli("--action", "version-replay", "--expect", inline, "--replay-file", str(cli.tmp / "r.json"))
    assert res.returncode == 0, res.stdout
    env = {
        e["name"]: e["value"]
        for e in cli.applied()["items"][1]["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["REPLAY_REQUEST_ID"] == "r-9" and env["REPLAY_ORDER_ID"] == "o-9"
    assert "replay passed: identical to the inline JSON" in res.stdout
    res, _ = cli(
        "--action", "version-replay", "--expect", '{"broken', "--replay-file", str(cli.tmp / "r.json")
    )
    assert res.returncode == 1 and "cannot read the expected replay body from the inline JSON" in res.stdout


def test_version_replay_expect_fails_and_prints_both_bodies_when_they_differ(cli):
    expected = cli.tmp / "before.json"
    expected.write_text(json.dumps(BODY))
    (cli.fake / "log").write_text(replay_log({**BODY, "model_version": "lr-v4", "risk_probability": 0.5}))
    res, _ = cli(
        "--action",
        "version-replay",
        "--expect",
        str(expected),
        "--replay-file",
        str(cli.tmp / "r.json"),
        env={},
    )
    assert res.returncode == 1 and "DIFFERS" in res.stdout
    assert '"model_version": "lr-v3"' in res.stdout and '"model_version": "lr-v4"' in res.stdout


def test_version_replay_defaults_come_from_the_ci_variables(cli):
    expected = cli.tmp / "before.json"
    expected.write_text(json.dumps(BODY))
    (cli.fake / "log").write_text(replay_log(BODY))
    res, _ = cli(
        "--action",
        "version-replay",
        "--replay-file",
        str(cli.tmp / "r.json"),
        env={"REPLAY_EXPECT": str(expected), "REPLAY_REQUEST_ID": "drill-replay-1", "REPLAY_ORDER_ID": "o-1"},
    )
    assert res.returncode == 0 and "identical" in res.stdout


def test_version_replay_job_failure_fails(cli):
    (cli.fake / "status").write_text("0,1,True")
    (cli.fake / "log").write_text("replay: status 401\n")
    res, _ = cli("--action", "version-replay", "--replay-file", str(cli.tmp / "r.json"))
    assert res.returncode == 1 and "replay FAILED" in res.stdout
    assert not (cli.tmp / "r.json").exists()


def test_version_replay_refuses_an_unsafe_request_id_before_creating_anything(cli):
    res, calls = cli("--action", "version-replay", "--request-id", "bad id; rm")
    assert res.returncode == 1 and "request id must match" in res.stdout
    assert "apply" not in calls


def test_replay_script_compiles():
    sys.path.insert(0, str(SMOKE))
    try:
        import drill

        compile(drill.REPLAY, "replay.py", "exec")
    finally:
        sys.path.pop(0)


# --- run-cronjob --------------------------------------------------------------------------------------------------

SCORE_LOG = (
    '{"level": "INFO", "msg": "scoring"}\n'
    '{"schema_version": "1.0", "scored": 12, "k": 2, "top": [{"rank": 1, "or\n'
    'der_id": "a", "risk_probability": 0.9}, {"rank": 2, "order_id": "b", "risk_probability": 0.8}]}\n'
)


def test_run_cronjob_creates_a_job_from_the_cronjob_and_rejoins_the_result(cli):
    (cli.fake / "log").write_text(SCORE_LOG)
    out = cli.tmp / "score-result.json"
    res, calls = cli("--action", "run-cronjob", "--result-file", str(out))
    assert res.returncode == 0, res.stdout
    assert (
        "kubectl create job --from=cronjob/promiseops-scoring promiseops-scoring-drill-5 -n g01-prod" in calls
    )
    assert '"scored": 12' in res.stdout and 'score top: {"rank": 1, "order_id": "a"' in res.stdout
    assert [row["order_id"] for row in json.loads(out.read_text())["top"]] == ["a", "b"]
    assert "run-cronjob passed" in res.stdout


def test_run_cronjob_fails_when_the_job_fails(cli):
    (cli.fake / "status").write_text("0,1,True")
    (cli.fake / "log").write_text(SCORE_LOG)
    res, _ = cli("--action", "run-cronjob", "--result-file", str(cli.tmp / "s.json"))
    assert res.returncode == 1 and "run-cronjob FAILED" in res.stdout


def test_run_cronjob_fails_without_a_json_result(cli):
    (cli.fake / "log").write_text('{"level": "INFO", "msg": "nothing to score"}\n')
    res, _ = cli("--action", "run-cronjob", "--result-file", str(cli.tmp / "s.json"))
    assert res.returncode == 1 and "no JSON result" in res.stdout
