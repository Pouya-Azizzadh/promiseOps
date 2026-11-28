"""ci/airflow_sync.py without a cluster: payload, zip, size limit, report secrecy and the apply gate."""

import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "airflow_sync.py"
DIGEST = "sha256:" + "0" * 64
COMMIT = "a" * 40
REPO = "registry.example/g01/app/worker"
MODEL = "logistic_regression-947c2e936b14"
MARKER = "UNIQUE_DAG_BODY_MARKER_7731"

spec = importlib.util.spec_from_file_location("airflow_sync", SCRIPT)
sync = importlib.util.module_from_spec(spec)
sys.modules["airflow_sync"] = sync
spec.loader.exec_module(sync)

FAKE_KUBECTL = r"""#!/usr/bin/env bash
echo "$*" >> "$FAKE_DIR/calls.log"
case "$1" in
  get)
    if [ -f "$FAKE_DIR/replaced-$3.json" ]; then cat "$FAKE_DIR/replaced-$3.json"; else cat "$FAKE_DIR/current-$3.json"; fi;;
  replace)
    cat > "$FAKE_DIR/last-replace.json"
    python3 -c "import json,os;d=os.environ['FAKE_DIR'];m=json.load(open(d+'/last-replace.json'));open(d+'/replaced-'+m['metadata']['name']+'.json','w').write(json.dumps(m))";;
  *) exit 1;;
esac
"""


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "dags").mkdir(parents=True)
    (r / "dags" / "a.py").write_text(f"# {MARKER}\nX = 1\n")
    (r / "dags" / "_private.py").write_text("Y = 2\n")
    (r / "dags" / "README.md").write_text("docs\n")
    (r / "dags" / ".hidden.py").write_text("Z = 3\n")
    (r / "src" / "promiseops" / "data").mkdir(parents=True)
    (r / "src" / "promiseops" / "__init__.py").write_text("")
    (r / "src" / "promiseops" / "data" / "__init__.py").write_text("X = 1\n")
    (r / "src" / "promiseops" / "__pycache__").mkdir()
    (r / "src" / "promiseops" / "__pycache__" / "x.py").write_text("bad\n")
    (r / "sql").mkdir()
    (r / "sql" / "001_schema.sql").write_text("CREATE TABLE IF NOT EXISTS t (x int);\n")
    (r / "release").mkdir()
    (r / "release" / "release.json").write_text(json.dumps({"model_version": MODEL}))
    (r / ".env").write_text("TOPSECRET=1\n")
    return r


@pytest.fixture
def cli(tmp_path, repo):
    fake = tmp_path / "fake"
    fake.mkdir()
    kubectl = fake / "kubectl"
    kubectl.write_text(FAKE_KUBECTL)
    kubectl.chmod(0o755)
    wb = tmp_path / "worker-build.json"
    wb.write_text(json.dumps({"containerimage.digest": DIGEST}))
    report = tmp_path / "report.txt"

    def run(*extra, **env):
        full = {
            "PATH": f"{fake}:/usr/bin:/bin",
            "HOME": str(tmp_path),
            "FAKE_DIR": str(fake),
            "CI_COMMIT_SHA": COMMIT,
            "CI_PIPELINE_ID": "42",
            "CI_REGISTRY_IMAGE": "registry.example/g01/app",
            **env,
        }
        cmd = [sys.executable, str(SCRIPT), "--repo", str(repo), "--worker-build", str(wb)]
        cmd += ["--report", str(report), *extra]
        res = subprocess.run(cmd, capture_output=True, text=True, env=full, timeout=120, check=False)
        return res, report, fake

    return run


def payload(repo):
    return sync.build_payload(repo, DIGEST, COMMIT, "42", REPO)


def test_payload_keys(repo):
    p = payload(repo)
    assert set(p["team-dags"]) == {"a.py", "promiseops_build.json", "promiseops.zip", ".airflowignore"}
    assert set(p["team-code"]) == {"promiseops.zip"}
    assert p["team-dags"]["promiseops.zip"] == p["team-code"]["promiseops.zip"]
    assert p["team-dags"][".airflowignore"] == b"promiseops.zip\n"
    doc = json.loads(p["team-dags"]["promiseops_build.json"])
    assert doc == {
        "schema_version": "1.0",
        "worker_image": f"{REPO}@{DIGEST}",
        "source_commit": COMMIT,
        "pipeline_id": "42",
        "training_code_sha256": sync.training_code_sha256(repo),
        "incumbent_model_version": MODEL,
    }
    assert len(doc["training_code_sha256"]) == 64


def training_repo(repo):
    (repo / "src" / "promiseops" / "model").mkdir()
    (repo / "src" / "promiseops" / "model" / "fit.py").write_text("A = 1\n")
    (repo / "src" / "promiseops" / "worker.py").write_text("W = 1\n")
    (repo / "requirements.lock").write_text("numpy==1.0\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "a.md").write_text("doc\n")
    return repo


def test_training_hash_changes_with_model_files(repo):
    training_repo(repo)
    before = sync.training_code_sha256(repo)
    (repo / "src" / "promiseops" / "model" / "fit.py").write_text("A = 2\n")
    assert sync.training_code_sha256(repo) != before


@pytest.mark.parametrize(
    "rel", ["dags/a.py", "docs/a.md", "src/promiseops/api/app.py", "src/promiseops/cli.py"]
)
def test_training_hash_ignores_other_files(repo, rel):
    training_repo(repo)
    before = sync.training_code_sha256(repo)
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("changed\n")
    assert sync.training_code_sha256(repo) == before


def test_training_hash_deterministic_and_skips_pycache(repo):
    training_repo(repo)
    first = sync.training_code_sha256(repo)
    (repo / "src" / "promiseops" / "model" / "__pycache__").mkdir()
    (repo / "src" / "promiseops" / "model" / "__pycache__" / "x.py").write_text("junk\n")
    assert sync.training_code_sha256(repo) == first == sync.training_code_sha256(repo)
    (repo / "requirements.lock").unlink()
    assert sync.training_code_sha256(repo) != first


def test_zip_is_deterministic_and_importable(repo, tmp_path):
    first, second = payload(repo), payload(repo)
    assert first["team-code"]["promiseops.zip"] == second["team-code"]["promiseops.zip"]
    z = tmp_path / "promiseops.zip"
    z.write_bytes(first["team-code"]["promiseops.zip"])
    code = "import sys; sys.path.insert(0, sys.argv[1]); import promiseops.data; print(promiseops.data.X)"
    res = subprocess.run(
        [sys.executable, "-I", "-c", code, str(z)], capture_output=True, text=True, check=False
    )
    assert res.stdout.strip() == "1", res.stderr


def test_zip_carries_the_schema_and_no_other_files(repo, tmp_path):
    import zipfile

    z = tmp_path / "promiseops.zip"
    z.write_bytes(payload(repo)["team-code"]["promiseops.zip"])
    names = zipfile.ZipFile(z).namelist()
    assert "sql/001_schema.sql" in names
    assert all(n.startswith(("promiseops/", "sql/")) for n in names) and not any(
        "pycache" in n for n in names
    )


@pytest.mark.parametrize("digest,commit", [("sha256:abc", COMMIT), (DIGEST, "abc"), (DIGEST.upper(), COMMIT)])
def test_invalid_digest_or_commit_raises(repo, digest, commit):
    with pytest.raises(ValueError):
        sync.build_payload(repo, digest, commit, "42", REPO)


@pytest.mark.parametrize("release", [None, "{}", '{"model_version": "v4"}', '{"model_version": 4}'])
def test_missing_or_bad_incumbent_model_version_raises(repo, release):
    path = repo / "release" / "release.json"
    if release is None:
        path.unlink()
    else:
        path.write_text(release)
    with pytest.raises(ValueError, match="model_version"):
        sync.build_payload(repo, DIGEST, COMMIT, "42", REPO)


def test_size_limit_raises_and_lists_keys(repo, monkeypatch):
    monkeypatch.setattr(sync, "MAX_CONFIGMAP_BYTES", 10)
    with pytest.raises(ValueError, match="a.py"):
        payload(repo)


def test_sensitive_key_names_refused(repo):
    (repo / "dags" / "my_token_dag.py").write_text("x = 1\n")
    with pytest.raises(ValueError, match="sensitive"):
        payload(repo)


def test_report_has_no_contents(repo, cli):
    lines = "\n".join(sync.report(payload(repo)))
    assert MARKER not in lines and "team-dags/a.py" in lines and "sha256=" in lines
    res, report, _fake = cli()
    assert res.returncode == 0
    assert MARKER not in res.stdout and MARKER not in report.read_text()
    assert "TOPSECRET" not in res.stdout


def test_dry_run_never_calls_kubectl(cli):
    res, report, fake = cli()
    assert res.returncode == 0 and report.exists()
    assert not (fake / "calls.log").exists()


def test_apply_without_flag_refused(cli):
    res, _report, fake = cli("--apply")
    assert res.returncode == 2
    assert "apply refused: set AIRFLOW_SYNC_APPLY=1" in res.stdout
    assert not (fake / "calls.log").exists()


def cm(name, data, annotations=None, binary=None):
    return {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {
            "name": name,
            "namespace": "g01-platform",
            "resourceVersion": "777",
            "labels": {"l": "v"},
            "annotations": annotations or {},
        },
        "data": data,
        **({"binaryData": binary} if binary else {}),
    }


def test_apply_replaces_and_verifies(cli):
    res, _report, fake = cli("--apply", AIRFLOW_SYNC_APPLY="1")  # no current files yet: expect failure
    assert res.returncode == 1
    (fake / "calls.log").unlink()
    ann = {"promiseops/managed-keys": "old.py,promiseops_build.json"}
    dags = cm("team-dags", {"README": "staff", "old.py": "o", "other.py": "mine?"}, ann)
    (fake / "current-team-dags.json").write_text(json.dumps(dags))
    code = cm("team-code", {"__init__.py": "# staff"})
    (fake / "current-team-code.json").write_text(json.dumps(code))
    res, _report, fake = cli("--apply", AIRFLOW_SYNC_APPLY="1")
    assert res.returncode == 0, res.stdout
    assert res.stdout.count("verified") == 5
    assert MARKER not in res.stdout
    m = json.loads((fake / "replaced-team-dags.json").read_text())
    assert m["data"]["README"] == "staff" and m["data"]["other.py"] == "mine?"
    assert "old.py" not in m["data"]
    assert MARKER in m["data"]["a.py"] and "promiseops_build.json" in m["data"]
    assert m["metadata"]["resourceVersion"] == "777"
    managed = ".airflowignore,a.py,promiseops.zip,promiseops_build.json"
    assert m["metadata"]["annotations"]["promiseops/managed-keys"] == managed
    assert base64.b64decode(m["binaryData"]["promiseops.zip"])[:2] == b"PK"
    z = json.loads((fake / "replaced-team-code.json").read_text())
    assert "promiseops.zip" in z["binaryData"] and z["data"] == {"__init__.py": "# staff"}
    assert base64.b64decode(z["binaryData"]["promiseops.zip"])[:2] == b"PK"


def test_render_keeps_foreign_binary_and_drops_old_managed():
    cur = cm(
        "team-code",
        {"__init__.py": "s"},
        {"promiseops/managed-keys": "promiseops.zip"},
        {"promiseops.zip": "QQ=="},
    )
    out = sync.render_configmap("team-code", "g01-platform", cur, {"promiseops.zip": b"PKx"}, COMMIT, "1")
    assert base64.b64decode(out["binaryData"]["promiseops.zip"]) == b"PKx"
    assert out["metadata"]["annotations"]["promiseops/pipeline-id"] == "1"


@pytest.mark.parametrize("bad", ["/worker", "", "Registry.example/Worker", "registry.example"])
def test_image_repo_must_be_host_and_path(repo, bad):
    with pytest.raises(ValueError, match="host/path"):
        sync.build_payload(repo, DIGEST, COMMIT, "42", bad)


def test_older_pipeline_does_not_overwrite_newer(cli):
    newer = {"promiseops/pipeline-id": "43"}
    (cli("--apply")[2] / "current-team-dags.json").write_text(
        json.dumps(cm("team-dags", {"README": "s"}, newer))
    )
    res, _report, fake = cli("--apply", AIRFLOW_SYNC_APPLY="1")
    assert res.returncode == 1
    assert "holds pipeline 43, newer than this pipeline 42" in res.stdout
    assert "replace" not in (fake / "calls.log").read_text()
