"""Publish the DAGs, the team code zip and the reviewed worker image digest to the Airflow configmaps."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

DAGS_CM = "team-dags"
CODE_CM = "team-code"
BUILD_JSON = "promiseops_build.json"
CODE_ZIP = "promiseops.zip"
AIRFLOW_IGNORE = ".airflowignore"
# The zip also ships beside the DAGs: the team-code mount does not expose our keys. Ignored so it is not parsed as a DAG.
IGNORE_BODY = f"{CODE_ZIP}\n".encode()
FIXED_NAMES = {BUILD_JSON, CODE_ZIP, AIRFLOW_IGNORE}
STAFF_KEYS = {DAGS_CM: {"README"}, CODE_CM: {"__init__.py"}}
MANAGED_ANNOTATION = "promiseops/managed-keys"
COMMIT_ANNOTATION = "promiseops/source-commit"
PIPELINE_ANNOTATION = "promiseops/pipeline-id"
MAX_CONFIGMAP_BYTES = 900 * 1024
KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
FORBIDDEN_PARTS = (".env", "secret", "key", "token")
ALLOWED_SUFFIXES = (".py", ".json", ".zip")
BINARY_SUFFIX = ".zip"
DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")
TRAINING_HASH_RE = re.compile(r"[0-9a-f]{64}")
MODEL_VERSION_RE = re.compile(r"[a-z_]+-[0-9a-f]{12}")
RELEASE_FILE = "release/release.json"
TRAINING_CODE_DIRS = ("src/promiseops/data", "src/promiseops/model")
TRAINING_CODE_FILES = (
    *(f"src/promiseops/{m}.py" for m in ("bundle", "tracking", "worker", "contracts", "db", "monitor")),
    "requirements.lock",
    "requirements-tracking.lock",
)
IMAGE_REPO_RE = re.compile(r"[a-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
CMD_TIMEOUT_S = 60
APPLY_FLAG = "AIRFLOW_SYNC_APPLY"

Payload = dict[str, dict[str, bytes]]


def check_key(name: str) -> None:
    """Raise ValueError unless name is a safe configmap key with an allowed extension."""
    if name in FIXED_NAMES:
        return
    if not KEY_RE.fullmatch(name):
        raise ValueError(f"refusing configmap key with unsafe characters: {name!r}")
    if not name.endswith(ALLOWED_SUFFIXES):
        raise ValueError(f"refusing configmap key with disallowed extension: {name}")
    lowered = name.lower()
    for part in FORBIDDEN_PARTS:
        if part in lowered:
            raise ValueError(f"refusing configmap key that looks sensitive ({part!r} in name): {name}")


def training_code_files(repo_root: Path) -> dict[str, Path]:
    """Return {relative POSIX path: file} for everything that changes a trained model."""
    root = Path(repo_root)
    candidates: list[Path] = []
    for sub in TRAINING_CODE_DIRS:
        candidates.extend((root / sub).rglob("*.py"))
    candidates.extend(root / name for name in TRAINING_CODE_FILES)
    candidates.extend((root / "sql").glob("*.sql"))
    found: dict[str, Path] = {}
    for path in candidates:
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts or path.is_symlink() or not path.is_file():
            continue
        found[rel.as_posix()] = path
    return found


def training_code_sha256(repo_root: Path) -> str:
    """Deterministic hash of the training code: sha256 over '<relpath>\0<sha256 of bytes>\n' lines, sorted by path."""
    digest = hashlib.sha256()
    for rel, path in sorted(training_code_files(repo_root).items()):
        digest.update(f"{rel}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def incumbent_model_version(repo_root: Path) -> str:
    """The model_version of release/release.json, the bundle the image ships as the incumbent."""
    path = Path(repo_root) / RELEASE_FILE
    try:
        version = json.loads(path.read_text(encoding="utf-8"))["model_version"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read model_version from {RELEASE_FILE}") from exc
    if not isinstance(version, str) or not MODEL_VERSION_RE.fullmatch(version):
        raise ValueError(f"{RELEASE_FILE} model_version must be <approach>-<12 hex>, got {version!r}")
    return version


def build_json(
    worker_digest: str, commit: str, pipeline_id: str, image_repo: str, training_code: str, model_version: str
) -> bytes:
    """Return the build metadata document after validating the digest and commit."""
    if not DIGEST_RE.fullmatch(worker_digest):
        raise ValueError("worker digest must be sha256: followed by 64 lowercase hex characters")
    if not COMMIT_RE.fullmatch(commit):
        raise ValueError("commit must be 40 lowercase hex characters")
    if not IMAGE_REPO_RE.fullmatch(image_repo):
        raise ValueError(f"image repository must be host/path, got {image_repo!r}")
    if not TRAINING_HASH_RE.fullmatch(training_code):
        raise ValueError("training code hash must be 64 lowercase hex characters")
    if not MODEL_VERSION_RE.fullmatch(model_version):
        raise ValueError("incumbent model version must be <approach>-<12 hex>")
    doc = {
        "schema_version": "1.0",
        "worker_image": f"{image_repo}@{worker_digest}",
        "source_commit": commit,
        "pipeline_id": str(pipeline_id),
        "training_code_sha256": training_code,
        "incumbent_model_version": model_version,
    }
    return (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("utf-8")


def collect_dags(repo_root: Path) -> dict[str, bytes]:
    """Return every flat dags/*.py file except names starting with _ or a dot."""
    found: dict[str, bytes] = {}
    for path in sorted((repo_root / "dags").glob("*.py")):
        if path.name.startswith(("_", ".")) or path.is_symlink() or not path.is_file():
            continue
        found[path.name] = path.read_bytes()
    return found


def build_zip(repo_root: Path) -> bytes:
    """Return a deterministic zip of src/promiseops/**/*.py (prefix promiseops/) and the DDL in sql/*.sql (prefix sql/)."""
    src = repo_root / "src"
    files = [
        p
        for p in (src / "promiseops").rglob("*.py")
        if p.is_file() and not p.is_symlink() and "__pycache__" not in p.parts
    ]
    if not files:
        raise ValueError("no python files found under src/promiseops")
    entries = {p.relative_to(src).as_posix(): p for p in files}
    for path in (repo_root / "sql").glob("*.sql"):
        if path.is_file() and not path.is_symlink():
            entries[f"sql/{path.name}"] = path
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, path in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, path.read_bytes())
    return buf.getvalue()


def stored_size(key: str, value: bytes) -> int:
    """Size a key takes in the configmap: base64-inflated for binary keys, raw otherwise."""
    if key.endswith(BINARY_SUFFIX):
        return math.ceil(len(value) / 3) * 4
    return len(value)


def check_size(name: str, entries: dict[str, bytes]) -> None:
    """Raise ValueError naming the five biggest keys when a configmap would exceed the limit."""
    total = sum(stored_size(k, v) for k, v in entries.items())
    if total <= MAX_CONFIGMAP_BYTES:
        return
    top = sorted(entries, key=lambda k: stored_size(k, entries[k]), reverse=True)[:5]
    listing = ", ".join(f"{k} ({stored_size(k, entries[k])} B)" for k in top)
    raise ValueError(f"{name} would be {total} B, over the {MAX_CONFIGMAP_BYTES} B limit; largest: {listing}")


def build_payload(
    repo_root: Path, worker_digest: str, commit: str, pipeline_id: str, image_repo: str
) -> Payload:
    """Return {"team-dags": {key: bytes}, "team-code": {key: bytes}} after all validation."""
    repo_root = Path(repo_root)
    dags = collect_dags(repo_root)
    dags[BUILD_JSON] = build_json(
        worker_digest,
        commit,
        pipeline_id,
        image_repo,
        training_code_sha256(repo_root),
        incumbent_model_version(repo_root),
    )
    code = {CODE_ZIP: build_zip(repo_root)}
    dags[CODE_ZIP] = code[CODE_ZIP]
    dags[AIRFLOW_IGNORE] = IGNORE_BODY
    payload: Payload = {DAGS_CM: dags, CODE_CM: code}
    for name, entries in payload.items():
        for key in entries:
            check_key(key)
        check_size(name, entries)
    return payload


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def report(payload: Payload) -> list[str]:
    """Return one line per key (name, size, sha256) and a total per configmap; never contents."""
    lines = []
    for name, entries in payload.items():
        for key in sorted(entries):
            lines.append(f"{name}/{key}  {len(entries[key])} B  sha256={sha(entries[key])}")
        total = sum(stored_size(k, v) for k, v in entries.items())
        lines.append(f"{name} total  {total} B of {MAX_CONFIGMAP_BYTES} B")
    return lines


def managed_keys(current: dict) -> set[str]:
    """Keys a previous sync recorded as ours in the configmap annotation."""
    raw = (current.get("metadata", {}).get("annotations") or {}).get(MANAGED_ANNOTATION, "")
    return {k for k in raw.split(",") if k}


def render_configmap(
    name: str,
    namespace: str,
    current: dict,
    payload_for_name: dict[str, bytes],
    commit: str = "",
    pipeline_id: str = "",
) -> dict:
    """Return the full ConfigMap to replace with: staff and foreign keys kept, our old keys dropped."""
    meta = current.get("metadata", {})
    drop = (managed_keys(current) - STAFF_KEYS.get(name, set())) | set(payload_for_name)
    data = {k: v for k, v in (current.get("data") or {}).items() if k not in drop}
    binary = {k: v for k, v in (current.get("binaryData") or {}).items() if k not in drop}
    for key, value in payload_for_name.items():
        if key.endswith(BINARY_SUFFIX):
            binary[key] = base64.b64encode(value).decode("ascii")
        else:
            data[key] = value.decode("utf-8")
    annotations = dict(meta.get("annotations") or {})
    annotations[MANAGED_ANNOTATION] = ",".join(sorted(payload_for_name))
    annotations[COMMIT_ANNOTATION] = commit
    annotations[PIPELINE_ANNOTATION] = str(pipeline_id)
    metadata = {"name": meta.get("name", name), "namespace": meta.get("namespace", namespace)}
    metadata["annotations"] = annotations
    if meta.get("labels"):
        metadata["labels"] = meta["labels"]
    if meta.get("resourceVersion"):
        metadata["resourceVersion"] = meta["resourceVersion"]
    manifest = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": metadata}
    if data:
        manifest["data"] = data
    if binary:
        manifest["binaryData"] = binary
    return manifest


def manifest_sizes(manifest: dict) -> dict[str, bytes]:
    """Return every key in a manifest as bytes, binaryData still base64-sized via .zip naming."""
    out = {k: v.encode("utf-8") for k, v in (manifest.get("data") or {}).items()}
    for k, v in (manifest.get("binaryData") or {}).items():
        out[k] = base64.b64decode(v)
    return out


def kubectl(args: list[str], stdin: str | None = None) -> tuple[str | None, str]:
    """Run kubectl. Return (stdout, "") or (None, one-line reason); stdout is never echoed."""
    try:
        proc = subprocess.run(
            ["kubectl", *args],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CMD_TIMEOUT_S,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - report the failure class only
        return None, f"unavailable: {type(exc).__name__}"
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return None, f"failed: {lines[0] if lines else 'no stderr'}"
    return proc.stdout, ""


def get_configmap(name: str, namespace: str) -> dict:
    out, err = kubectl(["get", "configmap", name, "-n", namespace, "-o", "json"])
    if out is None:
        raise RuntimeError(f"kubectl get configmap {name} {err}")
    try:
        parsed = json.loads(out)
    except ValueError as exc:
        raise RuntimeError(f"kubectl get configmap {name} returned unparseable JSON") from exc
    if not isinstance(parsed, dict):
        raise TypeError(f"kubectl get configmap {name} returned unexpected JSON")
    return parsed


def check_not_older(name: str, current: dict, pipeline: str) -> None:
    """Refuse to overwrite what a newer pipeline published (a late manual run of an old pipeline)."""
    published = (current.get("metadata", {}).get("annotations") or {}).get(PIPELINE_ANNOTATION, "")
    if published.isdigit() and pipeline.isdigit() and int(published) > int(pipeline):
        raise RuntimeError(f"{name} holds pipeline {published}, newer than this pipeline {pipeline}")


def apply_configmap(name: str, namespace: str, entries: dict[str, bytes], commit: str, pipeline: str) -> None:
    """Replace one configmap and verify each of our keys by sha256 after re-reading it."""
    current = get_configmap(name, namespace)
    check_not_older(name, current, pipeline)
    manifest = render_configmap(name, namespace, current, entries, commit, pipeline)
    check_size(name, manifest_sizes(manifest))
    out, err = kubectl(["replace", "-f", "-"], stdin=json.dumps(manifest))
    if out is None:
        raise RuntimeError(f"kubectl replace {name} {err}")
    after = manifest_sizes(get_configmap(name, namespace))
    for key in sorted(entries):
        if key not in after or sha(after[key]) != sha(entries[key]):
            raise RuntimeError(f"verification failed for {name}/{key}")
        print(f"{name}/{key}  {len(entries[key])} B  sha256={sha(entries[key])}  verified")


def read_digest(path: Path) -> str:
    try:
        return str(json.loads(Path(path).read_text(encoding="utf-8"))["containerimage.digest"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"cannot read containerimage.digest from {path}") from exc


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    team = os.environ.get("TEAM") or "g01"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--worker-build", default="worker-build.json")
    parser.add_argument("--image-repo", default=os.environ.get("CI_REGISTRY_IMAGE", "") + "/worker")
    parser.add_argument("--namespace", default=f"{team}-platform")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", default="airflow-sync-report.txt")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.apply and os.environ.get(APPLY_FLAG) != "1":
        print(f"apply refused: set {APPLY_FLAG}=1")
        return 2
    commit = os.environ.get("CI_COMMIT_SHA", "")
    pipeline = os.environ.get("CI_PIPELINE_ID", "")
    try:
        digest = read_digest(Path(args.worker_build))
        payload = build_payload(Path(args.repo), digest, commit, pipeline, args.image_repo)
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    lines = report(payload)
    mode = "apply" if args.apply else "dry-run"
    lines.insert(0, f"airflow sync {mode} namespace={args.namespace}")
    print("\n".join(lines))
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.apply:
        return 0
    try:
        for name, entries in payload.items():
            apply_configmap(name, args.namespace, entries, commit, pipeline)
    except (RuntimeError, ValueError, TypeError) as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
