"""The chart policy checker itself, on hand-written manifests (no helm needed)."""

import copy
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_chart", Path(__file__).parents[1] / "ci" / "check_chart.py"
)
check_chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_chart)

DIGEST = "r/app@sha256:" + "0" * 64


def api(replicas=1):
    spec = {"replicas": replicas} if replicas is not None else {}
    return {
        "kind": "Deployment",
        "metadata": {"name": "promiseops-api"},
        "spec": {
            **spec,
            "strategy": {"rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1}},
            "template": {
                "metadata": {"labels": {"app": "promiseops", "promiseops.io/http": "true"}},
                "spec": {
                    "terminationGracePeriodSeconds": 45,
                    "securityContext": {"runAsNonRoot": True},
                    "containers": [
                        {
                            "name": "api",
                            "image": DIGEST,
                            "ports": [{"containerPort": 8080}],
                            "securityContext": {
                                "allowPrivilegeEscalation": False,
                                "readOnlyRootFilesystem": True,
                            },
                            "lifecycle": {"preStop": {"exec": {"command": ["sleep", "10"]}}},
                            "readinessProbe": {"httpGet": {"path": "/readyz"}},
                            "livenessProbe": {"httpGet": {"path": "/healthz"}},
                            "resources": {
                                "requests": {"cpu": "250m", "memory": "512Mi"},
                                "limits": {"cpu": "750m", "memory": "768Mi"},
                            },
                        }
                    ],
                },
            },
        },
    }


def hpa():
    return {
        "kind": "HorizontalPodAutoscaler",
        "metadata": {"name": "h"},
        "spec": {"minReplicas": 2, "maxReplicas": 3},
    }


def metrics_service():
    return {
        "kind": "Service",
        "metadata": {"name": "promiseops-metrics"},
        "spec": {"clusterIP": "None", "ports": [{"port": 8080}]},
    }


def test_good_staging_and_prod():
    assert check_chart.check_docs([api()], "staging") == []
    assert check_chart.check_docs([api(None), hpa()], "prod") == []


def test_staging_rejects_hpa_and_metrics_service():
    errors = check_chart.check_docs([api(), hpa(), metrics_service()], "staging")
    assert len(errors) == 2
    assert any("promiseops-metrics" in e for e in errors)


def test_prod_requires_hpa_and_leaves_metrics_service_to_staff():
    errors = check_chart.check_docs([api(1), metrics_service()], "prod")
    text = " ".join(errors)
    assert "left to the HPA" in text and "exactly one HPA" in text and "staff own" in text


def test_scrape_label_and_port_required_on_api_only():
    bare = api()
    bare["spec"]["template"]["metadata"]["labels"] = {}
    bare["spec"]["template"]["spec"]["containers"][0]["ports"] = []
    text = " ".join(check_chart.check_docs([bare], "staging"))
    assert "app=promiseops" in text and "8080" in text
    assert "promiseops.io/http" in text
    scoring = cronjob()
    scoring["spec"]["jobTemplate"]["spec"]["template"]["metadata"] = {"labels": {"app": "promiseops"}}
    assert any("scoring pods" in e for e in check_chart.check_docs([api(), scoring], "staging"))


def test_bad_api_settings_are_listed():
    bad = copy.deepcopy(api())
    pod = bad["spec"]["template"]["spec"]
    c = pod["containers"][0]
    c["image"] = "r/app:latest"
    c["securityContext"] = {"privileged": True, "allowPrivilegeEscalation": True}
    c["resources"]["limits"]["cpu"] = "2"
    c["lifecycle"]["preStop"]["exec"]["command"] = ["sleep", "1"]
    c["readinessProbe"]["httpGet"]["path"] = "/healthz"
    pod["terminationGracePeriodSeconds"] = 30
    pod["volumes"] = [{"name": "v", "hostPath": {"path": "/"}}]
    bad["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] = 1
    text = " ".join(check_chart.check_docs([bad], "staging"))
    for needle in (
        "digest",
        "privileged",
        "allowPrivilegeEscalation",
        "750m",
        "preStop",
        "/readyz",
        "45",
        "hostPath",
        "maxUnavailable",
        "readOnlyRootFilesystem",
    ):
        assert needle in text, needle


def test_forbidden_kinds_and_service_types():
    docs = [
        api(),
        {"kind": "Ingress", "metadata": {"name": "i"}},
        {"kind": "ServiceAccount", "metadata": {"name": "s"}},
    ]
    docs.append({"kind": "Service", "metadata": {"name": "n"}, "spec": {"type": "NodePort"}})
    assert len(check_chart.check_docs(docs, "staging")) == 3


def cronjob(**overrides):
    container = {
        "name": "scoring",
        "image": DIGEST,
        "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True},
        "resources": {
            "requests": {"cpu": "250m", "memory": "512Mi"},
            "limits": {"cpu": "750m", "memory": "768Mi"},
        },
    }
    spec = {
        "concurrencyPolicy": "Forbid",
        "startingDeadlineSeconds": 300,
        "successfulJobsHistoryLimit": 3,
        "failedJobsHistoryLimit": 3,
        "jobTemplate": {
            "spec": {
                "backoffLimit": 1,
                "activeDeadlineSeconds": 1800,
                "template": {"spec": {"restartPolicy": "Never", "containers": [container]}},
            }
        },
    }
    spec.update(overrides)
    return {"kind": "CronJob", "metadata": {"name": "promiseops-scoring"}, "spec": spec}


def test_cronjob_rules():
    assert check_chart.check_docs([api(), cronjob()], "staging") == []
    errors = check_chart.check_docs(
        [api(), cronjob(concurrencyPolicy="Allow", startingDeadlineSeconds=None)], "staging"
    )
    assert any("Forbid" in e for e in errors) and any("startingDeadlineSeconds" in e for e in errors)


def test_requests_required_on_every_container():
    doc = api()
    del doc["spec"]["template"]["spec"]["containers"][0]["resources"]["requests"]
    errors = check_chart.check_docs([doc], "staging")
    assert any("requests must be set" in e for e in errors)


def test_cli_takes_the_environment_explicitly(tmp_path, capsys):
    import yaml

    staging, prod = tmp_path / "a.yaml", tmp_path / "b.yaml"
    staging.write_text(yaml.safe_dump_all([api()]))
    prod.write_text(yaml.safe_dump_all([api(None), hpa()]))
    assert check_chart.main(["--staging", str(staging), "--prod", str(prod)]) == 0
    # The same staging manifest checked as prod fails: no HPA and fixed replicas.
    assert check_chart.main(["--prod", str(staging)]) == 1
    assert "[prod]" in capsys.readouterr().out


def test_api_env_names_must_be_unique():
    doc = api()
    doc["spec"]["template"]["spec"]["containers"][0]["env"] = [
        {"name": "PROMISEOPS_RELEASE_DIR", "value": "/a"},
        {"name": "PROMISEOPS_RELEASE_DIR", "value": "/nonexistent"},
    ]
    assert any("more than once" in e for e in check_chart.check_docs([doc], "staging"))
