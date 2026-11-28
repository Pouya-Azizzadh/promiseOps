"""ci/deploy.py with fake helm and kubectl: digest gate, dry run, rollback history, post-deploy verification."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "deploy.py"
OLD = "sha256:" + "1" * 64
NEW = "sha256:" + "2" * 64

FAKE_HELM = r"""#!/usr/bin/env bash
echo "helm $*" >> "$FAKE_DIR/calls.log"
case "$1" in
  history) cat "$FAKE_DIR/history.json";;
  get) rev="${@: -3:1}"; cat "$FAKE_DIR/values-$rev.json";;  # --revision N, or the namespace for the current one
  upgrade) [ -f "$FAKE_DIR/fail-upgrade" ] && { echo "Error: UPGRADE FAILED: timed out" >&2; exit 1; }; echo "STATUS: deployed";;
  *) exit 1;;
esac
"""
FAKE_GIT = r"""#!/usr/bin/env bash
echo "git $*" >> "$FAKE_DIR/calls.log"
exit "$(cat "$FAKE_DIR/git_rc")"
"""
FAKE_KUBECTL = r"""#!/usr/bin/env bash
echo "kubectl $*" >> "$FAKE_DIR/calls.log"
case "$1" in
  rollout) echo 'deployment "promiseops-api" successfully rolled out';;
  get) case "$*" in *secrets*) cat "$FAKE_DIR/secrets.txt" 2>/dev/null || true;; *) printf '%s' "$(cat "$FAKE_DIR/image")";; esac;;
  delete) echo "secret deleted";;
  *) exit 1;;
esac
"""


@pytest.fixture
def cli(tmp_path):
    fake = tmp_path / "fake"
    fake.mkdir()
    for name, body in (("helm", FAKE_HELM), ("kubectl", FAKE_KUBECTL), ("git", FAKE_GIT)):
        (fake / name).write_text(body)
        (fake / name).chmod(0o755)
    (fake / "history.json").write_text(json.dumps([{"revision": 1}, {"revision": 2}]))
    (fake / "values-1.json").write_text(json.dumps({"image": {"digest": OLD}, "sourceCommit": "e" * 40}))
    (fake / "values-2.json").write_text(json.dumps({"image": {"digest": NEW}}))
    (fake / "git_rc").write_text("0")
    staging = {"image": {"digest": NEW}, "sourceCommit": "c" * 40}
    (fake / "values-g01-staging.json").write_text(json.dumps(staging))
    build = tmp_path / "build.json"
    build.write_text(json.dumps({"containerimage.digest": NEW}))

    def run(*args, image=f"r/app@{NEW}", team="g01"):
        (fake / "image").write_text(image)
        env = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "FAKE_DIR": str(fake),
            "CI_COMMIT_SHA": "d" * 40,
            "CI_REGISTRY_IMAGE": "registry.example/g01/promiseops",
            **({"TEAM": team} if team else {}),
        }
        res = subprocess.run(
            [sys.executable, str(SCRIPT), *args, "--deployed-file", str(fake / "deployed.json")],
            capture_output=True,
            text=True,
            env=env,
            cwd=ROOT,
            timeout=60,
            check=False,
        )
        calls = (fake / "calls.log").read_text() if (fake / "calls.log").exists() else ""
        return res, calls

    run.build = str(build)
    run.fake = fake
    return run


def test_dry_run_validates_on_the_server_and_waits_for_nothing(cli):
    res, calls = cli("--env", "staging", "--build", cli.build, "--dry-run")
    assert res.returncode == 0, res.stdout
    assert (
        f"-n g01-staging -f deploy/values-staging.yaml --set image.digest={NEW} --set-string sourceCommit="
        in calls
    )
    assert calls.rstrip().endswith("--dry-run=server")
    assert "--atomic" not in calls and "kubectl" not in calls


def test_deploy_is_atomic_and_verifies_the_running_digest(cli):
    res, calls = cli("--env", "prod", "--build", cli.build)
    assert res.returncode == 0, res.stdout
    assert "-f deploy/values-prod.yaml" in calls and "--atomic --wait --timeout 5m" in calls
    assert "kubectl rollout status deployment/promiseops-api -n g01-prod" in calls
    assert f"g01-prod/promiseops-api ready on {NEW}" in res.stdout


def test_deploy_fails_when_pods_run_another_digest(cli):
    res, _ = cli("--env", "staging", "--build", cli.build, image=f"r/app@{OLD}")
    assert res.returncode == 1 and "expected @" in res.stdout


def test_failed_upgrade_is_reported_without_verification(cli):
    (cli.fake / "fail-upgrade").write_text("")
    res, calls = cli("--env", "staging", "--build", cli.build)
    assert res.returncode == 1 and "UPGRADE FAILED" in res.stdout
    assert "kubectl rollout" not in calls and "get deployment" not in calls


def test_rollback_only_to_a_digest_from_the_release_history(cli):
    res, calls = cli("--env", "prod", "--rollback", OLD, image=f"r/app@{OLD}")
    assert res.returncode == 0, res.stdout
    assert (
        f"--set image.digest={OLD} --set-string sourceCommit={'e' * 40} --atomic" in calls
    )  # the image's commit
    res, calls = cli("--env", "prod", "--rollback", "sha256:" + "3" * 64)
    assert res.returncode == 1 and "not in the release history" in res.stdout
    assert "upgrade" not in calls.split("history")[-1]


@pytest.mark.parametrize("bad", ["latest", "sha256:abc", "sha256:" + "A" * 64])
def test_bad_digest_refused_before_helm_runs(cli, bad):
    res, calls = cli("--env", "prod", "--rollback", bad)
    assert res.returncode == 1 and "64 lowercase hex" in res.stdout
    assert calls == ""


def test_team_is_required(cli):
    res, calls = cli("--env", "staging", "--build", cli.build, team=None)
    assert res.returncode == 2 and calls == ""


def test_deploy_records_the_commit_and_what_was_deployed(cli):
    res, calls = cli("--env", "staging", "--build", cli.build)
    assert res.returncode == 0, res.stdout
    assert f"--set-string sourceCommit={'d' * 40}" in calls
    deployed = json.loads((cli.fake / "deployed.json").read_text())
    assert deployed == {
        "containerimage.digest": NEW,
        "repository": "registry.example/g01/promiseops/app",
        "source_commit": "d" * 40,
    }


def test_promote_deploys_the_digest_staging_runs_when_the_tree_matches(cli):
    res, calls = cli("--env", "prod", "--promote-from", "staging")
    assert res.returncode == 0, res.stdout
    assert (
        "kubectl rollout status deployment/promiseops-api -n g01-staging" in calls
    )  # staging is ready on it
    assert f"git diff --quiet {'c' * 40} HEAD" in calls
    assert (
        f"-n g01-prod -f deploy/values-prod.yaml --set image.digest={NEW} --set-string sourceCommit={'c' * 40}"
        in calls
    )
    assert "g01-prod/promiseops-api ready on" in res.stdout


def test_promote_refuses_a_tree_that_staging_did_not_validate(cli):
    (cli.fake / "git_rc").write_text("1")
    res, calls = cli("--env", "prod", "--promote-from", "staging")
    assert res.returncode == 1 and "differs from cccccccccccc" in res.stdout
    assert "upgrade" not in calls


def test_promote_refuses_a_staging_release_without_a_commit(cli):
    (cli.fake / "values-g01-staging.json").write_text(json.dumps({"image": {"digest": NEW}}))
    res, calls = cli("--env", "prod", "--promote-from", "staging")
    assert res.returncode == 1 and "has no source commit" in res.stdout
    assert "upgrade" not in calls


def test_rollback_records_the_restored_digest_and_its_commit_for_the_smoke_that_follows(cli):
    res, _ = cli("--env", "prod", "--rollback", OLD, image=f"r/app@{OLD}")
    assert res.returncode == 0, res.stdout
    assert json.loads((cli.fake / "deployed.json").read_text()) == {
        "containerimage.digest": OLD,
        "repository": "registry.example/g01/promiseops/app",
        "source_commit": "e" * 40,  # the commit that built the restored image, not this pipeline's
    }


def test_failed_rollback_leaves_no_deployed_file_for_the_smoke(cli):
    (cli.fake / "fail-upgrade").write_text("")
    res, _ = cli("--env", "prod", "--rollback", OLD)
    assert res.returncode == 1
    assert not (cli.fake / "deployed.json").exists()


def test_old_helm_revisions_are_pruned_before_the_upgrade_to_stay_under_the_secret_quota(cli):
    names = [f"sh.helm.release.v1.promiseops.v{n} {n}" for n in range(1, 19)]
    (cli.fake / "secrets.txt").write_text("\n".join(names) + "\n")
    res, calls = cli("--env", "staging", "--build", cli.build)
    assert res.returncode == 0, res.stdout
    deleted = [line.split()[3] for line in calls.splitlines() if line.startswith("kubectl delete secret")]
    assert deleted == [f"sh.helm.release.v1.promiseops.v{n}" for n in range(1, 11)]
    assert "pruned 10 old Helm revisions in g01-staging; 8 kept" in res.stdout
    order = calls.splitlines()
    first_upgrade = next(i for i, line in enumerate(order) if line.startswith("helm upgrade"))
    assert all(i < first_upgrade for i, line in enumerate(order) if line.startswith("kubectl delete"))
    assert "--history-max 10" in calls


def test_dry_run_never_deletes_revisions(cli):
    (cli.fake / "secrets.txt").write_text("sh.helm.release.v1.promiseops.v1 1\n" * 1)
    res, calls = cli("--env", "staging", "--build", cli.build, "--dry-run")
    assert res.returncode == 0
    assert "kubectl delete" not in calls and "get secrets" not in calls
