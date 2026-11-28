"""ci/probe_platform.py against a fake kubectl: one forbidden kind never hides the others, and no value leaks."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "probe_platform.py"

FAKE_KUBECTL = r"""#!/usr/bin/env bash
args="$*"
case "$args" in
  *"get namespaces"*) echo 'Error from server (Forbidden): namespaces is forbidden' >&2; exit 1;;
  *"auth can-i create"*) echo "no"; exit 1;;
  *"auth can-i"*) echo "secrets [get list]";;
  *"get serviceaccounts"*) echo 'Error from server (Forbidden): serviceaccounts is forbidden' >&2; exit 1;;
  *"get services -n g01-prod"*) echo "service/feed-gateway";;
  *"get secrets -n g01-prod -o name"*) echo "secret/runtime-config";;
  *"get secret/runtime-config"*go-template*) printf 'type=Opaque keys=PROMISEOPS_API_KEY,';;
  *"get configmap/team-dags"*go-template*) printf 'type=- keys=ingest.py,';;
  *"get configmap/team-code"*go-template*) printf 'type=- keys=code.tgz,';;
  *"-n g01-prod -o custom-columns"*) echo "feed-gateway ClusterIP 8000";;
  *"get "*) echo "";;
  *) echo "unexpected" >&2; exit 1;;
esac
"""


@pytest.fixture
def run(tmp_path):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(FAKE_KUBECTL)
    kubectl.chmod(0o755)

    def _run(**extra_env):
        env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "HOME": str(tmp_path), "TEAM": "g01", **extra_env}
        result = subprocess.run(
            [sys.executable, str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120, check=False
        )
        return result.returncode, result.stdout

    return _run


def test_forbidden_kind_does_not_hide_others(run):
    code, out = run()
    assert code == 0
    assert "serviceaccounts: failed: Error from server (Forbidden)" in out
    assert "secrets: secret/runtime-config" in out
    assert "secret/runtime-config type=Opaque keys=PROMISEOPS_API_KEY," in out
    assert "configmap/team-dags type=- keys=ingest.py," in out
    assert "configmap/team-code type=- keys=code.tgz," in out


def test_no_values_paths_or_credentials_are_printed(run):
    code, out = run(
        COMPANY_FEED_KEY="supersecret-token",
        COMPANY_GATEWAY_URL="https://user:pw@gateway.example:8443/base/path?key=abc",
    )
    assert code == 0
    assert "COMPANY_FEED_KEY" in out
    assert "COMPANY_GATEWAY_URL -> https://gateway.example:8443" in out
    for leaked in ("supersecret-token", "user:", ":pw", "/base/path", "key=abc"):
        assert leaked not in out


def test_configmap_files_and_staff_tools_are_not_printed(run):
    _, out = run()
    assert "Put DAG files here." not in out
    assert "== ingress" not in out and "== toolbox" not in out


def test_gateway_service_found_in_cluster_is_probed(run):
    _, out = run()
    assert "http://feed-gateway.g01-prod.svc.cluster.local:8000 ->" in out


def _probe_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("probe_platform", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_secret_values_are_never_requested():
    source = SCRIPT.read_text()
    assert "-o yaml" not in source and "-o json" not in source and "describe" not in source
    probe = _probe_module()
    assert "{{$k}}" in probe.KEYS_TEMPLATE and "{{$v}}" not in probe.KEYS_TEMPLATE


@pytest.mark.skipif(os.name != "posix", reason="fake kubectl is a shell script")
def test_exit_code_is_zero_without_kubectl(tmp_path):
    env = {"PATH": str(tmp_path), "HOME": str(tmp_path), "TEAM": "g01"}
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], capture_output=True, text=True, env=env, timeout=120, check=False
    )
    assert result.returncode == 0
    assert "unavailable: FileNotFoundError" in result.stdout
