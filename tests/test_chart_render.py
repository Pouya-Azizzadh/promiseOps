"""Render the real chart with helm (skipped where helm is missing) and run the policy checker on it."""

import importlib.util
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
CHART = ROOT / "deploy" / "chart" / "promiseops"
DIGEST = "sha256:" + "0" * 64
pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm not installed")

_spec = importlib.util.spec_from_file_location("check_chart", ROOT / "ci" / "check_chart.py")
check_chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_chart)


def render(env, *sets):
    args = ["helm", "template", "promiseops", str(CHART), "-f", str(ROOT / "deploy" / f"values-{env}.yaml")]
    for item in sets:
        args += ["--set", item]
    return subprocess.run(args, capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_rendered_chart_passes_policy(env):
    result = render(env, f"image.digest={DIGEST}", "scoring.enabled=true")
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if d]
    assert check_chart.check_docs(docs, env) == []
    assert any(d["kind"] == "CronJob" for d in docs)


@pytest.mark.parametrize("digest", ["", "latest", "sha256:abc", "sha256:" + "G" * 64])
def test_render_refuses_anything_but_a_digest(digest):
    result = render("staging", f"image.digest={digest}")
    assert result.returncode != 0
    assert "image.digest" in result.stderr


def test_staff_secret_names_and_scrape_label():
    docs = [d for d in yaml.safe_load_all(render("prod", f"image.digest={DIGEST}").stdout) if d]
    assert not any(d["kind"] == "Service" and d["metadata"]["name"] == "promiseops-metrics" for d in docs)
    pod = next(d for d in docs if d["kind"] == "Deployment")["spec"]["template"]
    assert pod["metadata"]["labels"]["app"] == "promiseops"
    assert pod["spec"]["imagePullSecrets"] == [{"name": "registry-pull"}]
    assert pod["spec"]["containers"][0]["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]


def test_optional_secret_names_render_only_when_set():
    bare = render("prod", f"image.digest={DIGEST}", "imagePullSecret=", "runtimeConfigSecret=").stdout
    assert "secretRef" not in bare and "secretKeyRef" not in bare and "imagePullSecrets" not in bare
    full = render(
        "prod", f"image.digest={DIGEST}", "runtimeConfigSecret=runtime-config", "imagePullSecret=regcred"
    ).stdout
    pod = next(d for d in yaml.safe_load_all(full) if d and d["kind"] == "Deployment")["spec"]["template"][
        "spec"
    ]
    assert pod["imagePullSecrets"] == [{"name": "regcred"}]
    assert pod["containers"][0]["envFrom"] == [{"secretRef": {"name": "runtime-config"}}]


def _api_container(rendered):
    deployment = next(d for d in yaml.safe_load_all(rendered) if d and d["kind"] == "Deployment")
    return deployment["spec"]["template"]["spec"]["containers"][0]


def test_extra_env_defaults_to_nothing_extra():
    env = _api_container(render("prod", f"image.digest={DIGEST}").stdout)["env"]
    assert [e["name"] for e in env] == ["PROMISEOPS_RELEASE_DIR", "OMP_NUM_THREADS"]
    assert env[0]["value"] == "/opt/promiseops/release"


def test_extra_env_is_appended_to_the_api_only_and_replaces_a_fixed_entry():
    extra = (
        'api.extraEnv=[{"name":"PROMISEOPS_RELEASE_DIR","value":"/nonexistent"},'
        '{"name":"MLFLOW_TRACKING_URI","value":"http://127.0.0.1:9"}]'
    )
    args = ["helm", "template", "promiseops", str(CHART), "-f", str(ROOT / "deploy" / "values-prod.yaml")]
    args += ["--set", f"image.digest={DIGEST}", "--set", "scoring.enabled=true", "--set-json", extra]
    result = subprocess.run(args, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    docs = [d for d in yaml.safe_load_all(result.stdout) if d]
    env = _api_container(result.stdout)["env"]
    assert [(e["name"], e["value"]) for e in env] == [
        ("OMP_NUM_THREADS", "1"),
        ("PROMISEOPS_RELEASE_DIR", "/nonexistent"),
        ("MLFLOW_TRACKING_URI", "http://127.0.0.1:9"),
    ]
    cron = next(d for d in docs if d["kind"] == "CronJob")
    cron_env = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert {e["name"] for e in cron_env} == {"PROMISEOPS_RELEASE_DIR", "OMP_NUM_THREADS"}
    assert check_chart.check_docs(docs, "prod") == []


def test_prod_cronjob_scores_on_the_data_clock():
    docs = [d for d in yaml.safe_load_all(render("prod", f"image.digest={DIGEST}").stdout) if d]
    cron = next(d for d in docs if d["kind"] == "CronJob")
    command = cron["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["command"]
    assert command == ["promiseops", "score", "--as-of", "data", "--window-hours", "336"]


@pytest.mark.parametrize("env", ["staging", "prod"])
def test_ingress_backend_service_matches_the_staff_route(env):
    docs = [d for d in yaml.safe_load_all(render(env, f"image.digest={DIGEST}").stdout) if d]
    service = next(d for d in docs if d["kind"] == "Service" and d["metadata"]["name"] == "promiseops")
    assert service["spec"]["type"] == "ClusterIP"
    assert service["spec"]["ports"] == [
        {"name": "http", "port": 8080, "targetPort": "http", "protocol": "TCP"}
    ]
    deployment = next(d for d in docs if d["kind"] == "Deployment")
    pod_labels = deployment["spec"]["template"]["metadata"]["labels"]
    assert all(pod_labels.get(k) == v for k, v in service["spec"]["selector"].items())
    assert pod_labels["promiseops.io/http"] == "true"
    cron = [d for d in docs if d["kind"] == "CronJob"]
    for job in cron:
        assert "promiseops.io/http" not in job["spec"]["jobTemplate"]["spec"]["template"]["metadata"].get(
            "labels", {}
        )
