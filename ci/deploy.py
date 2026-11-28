"""Deploy, dry-run or roll back the chart by image digest; never prints values or secrets.

python ci/deploy.py --env staging --build build.json --dry-run   # server-side validation, creates nothing
python ci/deploy.py --env staging --build build.json             # helm upgrade --install --atomic --wait
python ci/deploy.py --env prod --promote-from staging            # the digest staging runs, if this tree is staging's
python ci/deploy.py --env prod --rollback sha256:<64 hex>        # only a digest this release ran before

Every deploy records the source commit in the release (`sourceCommit`) and writes deployed.json (repository, digest,
commit) for the smoke, load and scoring jobs that follow.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RELEASE = "promiseops"
CHART = "deploy/chart/promiseops"
DEPLOYMENT = f"{RELEASE}-api"
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
DEPLOYED_FILE = Path("deployed.json")
TIMEOUT = "5m"
CMD_TIMEOUT_S = 600
# Helm stores each revision as a Secret and the namespaces allow 20 Secrets (two belong to staff). Helm prunes only
# after it has written the new revision, so prune before: keep room for two (an --atomic failure adds its rollback).
HISTORY_MAX = 10
KEEP_BEFORE_UPGRADE = HISTORY_MAX - 2
RELEASE_SECRETS = 'jsonpath={range .items[*]}{.metadata.name} {.metadata.labels.version}{"\\n"}{end}'


def run(args: list[str], capture: bool = False) -> str:
    """Run a command; print it (it carries no secrets); raise with its first stderr line on failure."""
    print("+", " ".join(args), flush=True)
    proc = subprocess.run(args, capture_output=True, text=True, timeout=CMD_TIMEOUT_S, check=False)
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        raise RuntimeError(f"{args[0]} {args[1]} failed: {lines[-1] if lines else 'no stderr'}")
    if not capture and proc.stdout.strip():
        print(proc.stdout.strip().splitlines()[-1])  # helm/kubectl status line only
    return proc.stdout


def read_digest(path: Path) -> str:
    try:
        digest = str(json.loads(path.read_text(encoding="utf-8"))["containerimage.digest"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read containerimage.digest from {path}") from exc
    return check_digest(digest)


def check_digest(digest: str) -> str:
    if not DIGEST_RE.fullmatch(digest):
        raise ValueError("digest must be sha256: followed by 64 lowercase hex characters")
    return digest


def helm_upgrade(
    env: str,
    namespace: str,
    digest: str,
    dry_run: bool,
    commit: str = "",
) -> list[str]:
    args = [
        "helm",
        "upgrade",
        "--install",
        RELEASE,
        CHART,
        "-n",
        namespace,
        "-f",
        f"deploy/values-{env}.yaml",
    ]
    args += ["--set", f"image.digest={digest}"]
    if commit:
        args += ["--set-string", f"sourceCommit={commit}"]
    if dry_run:
        return [*args, "--dry-run=server"]
    return [*args, "--atomic", "--wait", "--timeout", TIMEOUT, "--history-max", str(HISTORY_MAX)]


def prune_history(namespace: str, keep: int = KEEP_BEFORE_UPGRADE) -> list[str]:
    """Delete the oldest Helm release Secrets of this release so at most `keep` remain; return the names deleted."""
    out = run(
        [
            "kubectl",
            "get",
            "secrets",
            "-n",
            namespace,
            "-l",
            f"owner=helm,name={RELEASE}",
            "-o",
            RELEASE_SECRETS,
        ],
        capture=True,
    )
    revisions = sorted(
        (int(version), name)
        for name, version in (line.split() for line in out.splitlines() if len(line.split()) == 2)
        if version.isdigit()
    )
    old = [name for _, name in revisions[: max(0, len(revisions) - keep)]]
    for name in old:
        run(["kubectl", "delete", "secret", name, "-n", namespace])
    if old:
        print(f"pruned {len(old)} old Helm revisions in {namespace}; {keep} kept")
    return old


def deployed_digests(namespace: str) -> dict[str, str]:
    """{digest: source commit} of every revision Helm still keeps for the release, newest first."""
    history = json.loads(run(["helm", "history", RELEASE, "-n", namespace, "-o", "json"], capture=True))
    digests: dict[str, str] = {}
    for entry in sorted(history, key=lambda h: h["revision"], reverse=True):
        values = run(
            [
                "helm",
                "get",
                "values",
                RELEASE,
                "-n",
                namespace,
                "--revision",
                str(entry["revision"]),
                "-o",
                "json",
            ],
            capture=True,
        )
        parsed = json.loads(values) or {}
        digest = (parsed.get("image") or {}).get("digest")
        if digest and digest not in digests:
            digests[digest] = str(parsed.get("sourceCommit", ""))
    return digests


def current_values(namespace: str) -> dict:
    return (
        json.loads(run(["helm", "get", "values", RELEASE, "-n", namespace, "-o", "json"], capture=True)) or {}
    )


def promotable(source_namespace: str) -> tuple[str, str]:
    """(digest, commit) that the source environment runs and verified, if this checkout has exactly that tree."""
    values = current_values(source_namespace)
    digest = check_digest(str((values.get("image") or {}).get("digest", "")))
    commit = str(values.get("sourceCommit", ""))
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError(f"{source_namespace} release has no source commit; redeploy staging from main first")
    verify(source_namespace, digest)
    diff = subprocess.run(
        ["git", "diff", "--quiet", commit, "HEAD"], capture_output=True, text=True, check=False
    )
    if diff.returncode != 0:
        why = "differs from" if diff.returncode == 1 else "cannot be compared with"
        raise ValueError(
            f"this commit {why} {commit[:12]}, which {source_namespace} validated; deploy this commit to staging first"
        )
    print(f"promoting {digest} validated in {source_namespace} at {commit[:12]}")
    return digest, commit


def write_deployed(path: Path, digest: str, commit: str) -> None:
    repository = os.environ.get("CI_REGISTRY_IMAGE", "") + "/app"
    path.write_text(
        json.dumps({"containerimage.digest": digest, "repository": repository, "source_commit": commit})
        + "\n",
        encoding="utf-8",
    )


def verify(namespace: str, digest: str) -> None:
    """The rollout is complete (readiness probe /readyz passed) and the pods run exactly this digest."""
    run(["kubectl", "rollout", "status", f"deployment/{DEPLOYMENT}", "-n", namespace, "--timeout=180s"])
    path = "jsonpath={.spec.template.spec.containers[0].image}"
    image = run(["kubectl", "get", f"deployment/{DEPLOYMENT}", "-n", namespace, "-o", path], capture=True)
    if not image.strip().endswith("@" + digest):
        raise RuntimeError(f"{DEPLOYMENT} runs {image.strip()}, expected @{digest}")
    print(f"{namespace}/{DEPLOYMENT} ready on {digest}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", choices=["staging", "prod"], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--build", type=Path, help="build.json of build-own-image")
    source.add_argument("--rollback", metavar="DIGEST", help="digest of an earlier revision of this release")
    source.add_argument(
        "--promote-from", choices=["staging"], help="deploy the digest this environment validated"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--deployed-file", type=Path, default=DEPLOYED_FILE, help="where to record what was deployed"
    )
    args = parser.parse_args(argv)
    team = os.environ.get("TEAM")
    if not team:
        print("error: TEAM is not set")
        return 2
    namespace = f"{team}-{args.env}"
    commit = os.environ.get("CI_COMMIT_SHA", "")
    try:
        if args.promote_from:
            digest, commit = promotable(f"{team}-{args.promote_from}")
        elif args.rollback:
            digest = check_digest(args.rollback)
            known = deployed_digests(namespace)
            if digest not in known:
                raise ValueError(
                    f"{digest} is not in the release history of {namespace} ({len(known)} digests)"
                )
            # Record the commit that built the restored image, not this pipeline's commit.
            commit = known[digest] or commit
        else:
            digest = read_digest(args.build)
        if not args.dry_run:
            prune_history(namespace)
        run(helm_upgrade(args.env, namespace, digest, args.dry_run, commit))
        if not args.dry_run:
            verify(namespace, digest)
            write_deployed(args.deployed_file, digest, commit)
    except (ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
