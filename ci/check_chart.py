"""Static policy checks on rendered chart manifests (no cluster, no helm needed).

Usage: python ci/check_chart.py --staging rendered-staging.yaml --prod rendered-prod.yaml
Each file is checked against the rules of the environment it is given for.
"""

import argparse
import sys

import yaml

FORBIDDEN_KINDS = {
    "Ingress",
    "NetworkPolicy",
    "Role",
    "RoleBinding",
    "ClusterRole",
    "ClusterRoleBinding",
    "Namespace",
    "PodDisruptionBudget",
    "ServiceAccount",
}


def _pod_specs(doc):
    kind = doc.get("kind")
    spec = doc.get("spec") or {}
    if kind in ("Deployment", "StatefulSet", "DaemonSet", "Job"):
        yield (spec.get("template") or {}).get("spec") or {}
    elif kind == "CronJob":
        yield (((spec.get("jobTemplate") or {}).get("spec") or {}).get("template") or {}).get("spec") or {}
    elif kind == "Pod":
        yield spec


def _containers(pod):
    return list(pod.get("containers") or []) + list(pod.get("initContainers") or [])


def check_docs(docs, env):
    """Return a list of failure strings for the rendered documents of one environment."""
    docs = [d for d in docs if isinstance(d, dict)]
    errors = []

    def fail(msg):
        errors.append(f"[{env}] {msg}")

    for doc in docs:
        name = f"{doc.get('kind')}/{(doc.get('metadata') or {}).get('name')}"
        if doc.get("kind") in FORBIDDEN_KINDS:
            fail(f"{name}: kind not allowed")
        if doc.get("kind") == "Service" and (doc.get("spec") or {}).get("type") in (
            "NodePort",
            "LoadBalancer",
        ):
            fail(f"{name}: Service type {doc['spec']['type']} not allowed")
        for pod in _pod_specs(doc):
            for vol in pod.get("volumes") or []:
                if "hostPath" in vol:
                    fail(f"{name}: hostPath volume {vol.get('name')}")
            for key in ("hostNetwork", "hostPID", "hostIPC"):
                if pod.get(key):
                    fail(f"{name}: {key} not allowed")
            for c in _containers(pod):
                sc = c.get("securityContext") or {}
                if sc.get("privileged"):
                    fail(f"{name}/{c.get('name')}: privileged")
                if sc.get("allowPrivilegeEscalation") is not False:
                    fail(f"{name}/{c.get('name')}: allowPrivilegeEscalation must be false")
                if "@sha256:" not in str(c.get("image", "")):
                    fail(f"{name}/{c.get('name')}: image is not pinned by digest: {c.get('image')}")
                requests = (c.get("resources") or {}).get("requests") or {}
                if not requests.get("cpu") or not requests.get("memory"):
                    fail(f"{name}/{c.get('name')}: cpu and memory requests must be set (HPA and scheduling)")

    deployments = [d for d in docs if d.get("kind") == "Deployment"]
    api = next((d for d in deployments if d["metadata"]["name"].endswith("-api")), None)
    if api is None:
        fail("no API Deployment (name ending -api)")
    else:
        _check_api(api, fail, env)

    for cron in (d for d in docs if d.get("kind") == "CronJob"):
        _check_cronjob(cron, fail)
        labels = cron["spec"]["jobTemplate"]["spec"]["template"].get("metadata", {}).get("labels") or {}
        if labels.get(SCRAPE_LABEL[0]) == SCRAPE_LABEL[1]:
            fail("scoring pods must not carry the metrics scrape label app=promiseops")

    hpas = [d for d in docs if d.get("kind") == "HorizontalPodAutoscaler"]
    metrics_services = [
        d for d in docs if d.get("kind") == "Service" and d["metadata"]["name"] == "promiseops-metrics"
    ]
    if metrics_services:
        fail("must not render promiseops-metrics: staff own that Service")
    if env == "prod":
        if api is not None and "replicas" in api["spec"]:
            fail("API replicas must be left to the HPA in prod (no spec.replicas)")
        if len(hpas) != 1:
            fail(f"expected exactly one HPA, found {len(hpas)}")
        else:
            h = hpas[0]["spec"]
            if h.get("minReplicas") != 2 or h.get("maxReplicas") != 3:
                fail(f"HPA must be min 2 max 3, got {h.get('minReplicas')}/{h.get('maxReplicas')}")
    else:
        if hpas:
            fail("staging must not render an HPA")
    return errors


SCRAPE_LABEL = ("app", "promiseops")  # selector of the staff Service promiseops-metrics in prod
INGRESS_LABEL = (
    "promiseops.io/http",
    "true",
)  # staff NetworkPolicy: Traefik may reach 8080 only on these pods


def _check_api(api, fail, env):
    spec = api["spec"]
    labels = (spec["template"].get("metadata") or {}).get("labels") or {}
    if labels.get(SCRAPE_LABEL[0]) != SCRAPE_LABEL[1]:
        fail("API pods must carry app=promiseops so the staff metrics Service selects them")
    if labels.get(INGRESS_LABEL[0]) != INGRESS_LABEL[1]:
        fail('API pods must carry promiseops.io/http: "true" so the staff NetworkPolicy admits Traefik')
    ports = [
        p.get("containerPort")
        for c in spec["template"]["spec"].get("containers") or []
        for p in c.get("ports") or []
    ]
    if 8080 not in ports:
        fail("API container must listen on 8080 (metrics Service target port)")
    rolling = (spec.get("strategy") or {}).get("rollingUpdate") or {}
    if rolling.get("maxUnavailable") != 0:
        fail("API maxUnavailable must be 0")
    pod = spec["template"]["spec"]
    if pod.get("terminationGracePeriodSeconds") != 45:
        fail("API terminationGracePeriodSeconds must be 45")
    if (pod.get("securityContext") or {}).get("runAsNonRoot") is not True:
        fail("API pod runAsNonRoot must be true")
    containers = pod.get("containers") or []
    if not containers:
        fail("API Deployment has no containers")
        return
    c = containers[0]
    names = [e.get("name") for e in c.get("env") or []]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        fail(f"API env defines {', '.join(dupes)} more than once (api.extraEnv must replace, not repeat)")
    limits = (c.get("resources") or {}).get("limits") or {}
    if str(limits.get("cpu")) != "750m" or str(limits.get("memory")) != "768Mi":
        fail(f"API limits must be cpu 750m / memory 768Mi, got {limits}")
    if (c.get("securityContext") or {}).get("readOnlyRootFilesystem") is not True:
        fail("API readOnlyRootFilesystem must be true")
    pre = ((c.get("lifecycle") or {}).get("preStop") or {}).get("exec", {}).get("command")
    if pre != ["sleep", "10"]:
        fail(f"API preStop must be sleep 10, got {pre}")
    ready = ((c.get("readinessProbe") or {}).get("httpGet") or {}).get("path")
    live = ((c.get("livenessProbe") or {}).get("httpGet") or {}).get("path")
    if ready != "/readyz":
        fail(f"API readiness path must be /readyz, got {ready}")
    if live != "/healthz":
        fail(f"API liveness path must be /healthz, got {live}")


def _check_cronjob(cron, fail):
    """Bounded, non-overlapping scoring runs that fit next to three API replicas (deploy/README.md)."""
    name = f"CronJob/{cron['metadata']['name']}"
    spec = cron["spec"]
    job = spec["jobTemplate"]["spec"]
    pod = job["template"]["spec"]
    if spec.get("concurrencyPolicy") != "Forbid":
        fail(f"{name}: concurrencyPolicy must be Forbid")
    if not spec.get("startingDeadlineSeconds"):
        fail(f"{name}: startingDeadlineSeconds must be set")
    for key in ("successfulJobsHistoryLimit", "failedJobsHistoryLimit"):
        if spec.get(key) is None:
            fail(f"{name}: {key} must be set")
    if not job.get("activeDeadlineSeconds"):
        fail(f"{name}: activeDeadlineSeconds must be set")
    if job.get("backoffLimit") is None or job["backoffLimit"] > 2:
        fail(f"{name}: backoffLimit must be set and at most 2")
    if pod.get("restartPolicy") != "Never":
        fail(f"{name}: restartPolicy must be Never")
    for c in pod.get("containers") or []:
        limits = (c.get("resources") or {}).get("limits") or {}
        if str(limits.get("cpu")) != "750m" or str(limits.get("memory")) != "768Mi":
            fail(f"{name}: limits must be cpu 750m / memory 768Mi, got {limits}")
        if (c.get("securityContext") or {}).get("readOnlyRootFilesystem") is not True:
            fail(f"{name}: readOnlyRootFilesystem must be true")


def check_file(path, env):
    with open(path, encoding="utf-8") as fh:
        docs = list(yaml.safe_load_all(fh))
    return check_docs(docs, env)


def main(argv):
    parser = argparse.ArgumentParser(description="Policy checks on rendered chart manifests.")
    parser.add_argument("--staging", action="append", default=[], metavar="RENDERED.yaml")
    parser.add_argument("--prod", action="append", default=[], metavar="RENDERED.yaml")
    args = parser.parse_args(argv)
    files = [(path, "staging") for path in args.staging] + [(path, "prod") for path in args.prod]
    if not files:
        parser.error("give at least one --staging or --prod file")
    errors = []
    for path, env in files:
        errors += check_file(path, env)
    if errors:
        print("chart check FAILED:")
        for e in errors:
            print(" -", e)
        return 1
    print(f"chart check passed for {len(files)} file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
