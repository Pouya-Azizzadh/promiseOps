"""Report how the team platform is wired (names, endpoints, reachability) without printing secret values."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ENV_NAME_RE = re.compile(
    r"PROMISEOPS|GATEWAY|FEED|MLFLOW|DATABASE|POSTGRES|TEAM|PROMETHEUS|GRAFANA|AIRFLOW|KUBE|HELM|BUILDKIT|REGISTRY"
)
TEAM_RE = re.compile(r"g\d\d")
DEFAULT_TEAM = "g01"
URL_PREFIXES = ("http://", "https://", "postgres")
SERVICE_NAME_RE = re.compile(r"gateway|feed", re.IGNORECASE)
SVC_COLUMNS = "NAME:.metadata.name,TYPE:.spec.type,PORTS:.spec.ports[*].port"
CMD_TIMEOUT_S = 20
HTTP_TIMEOUT_S = 5


def endpoint(value: str) -> str:
    """Return scheme://host:port for a URL, dropping path, query, user and password."""
    try:
        parts = urllib.parse.urlsplit(value)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "(unparseable)"
    if not parts.scheme or not host:
        return "(no host)"
    if ":" in host:
        host = f"[{host}]"
    hostport = host if port is None else f"{host}:{port}"
    return f"{parts.scheme}://{hostport}"


def team_from_env() -> tuple[str, bool]:
    """Return (team, valid). Only a value shaped like g01 is used in kubectl arguments."""
    raw = os.environ.get("TEAM", "")
    if TEAM_RE.fullmatch(raw):
        return raw, True
    return DEFAULT_TEAM, False


def capture(cmd: list[str]) -> tuple[str | None, str]:
    """Run a command with a timeout. Return (stdout, "") or (None, one-line reason)."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CMD_TIMEOUT_S,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        return None, f"unavailable: {type(exc).__name__}"
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        return None, f"failed: {lines[0] if lines else 'no stderr'}"
    return proc.stdout, ""


def show(cmd: list[str]) -> str | None:
    """Print a command's stdout, or a one-line failure reason. Return stdout or None."""
    out, err = capture(cmd)
    if out is None:
        print(err)
    else:
        print(out.rstrip() or "(no output)")
    return out


def section_env(team: str, team_valid: bool) -> None:
    print("== env names")
    names = sorted(name for name in os.environ if ENV_NAME_RE.search(name))
    for name in names:
        print(name)
    for name in names:
        value = os.environ[name]
        if value.startswith(URL_PREFIXES):
            print(f"{name} -> {endpoint(value)}")
    if team_valid:
        print(f"TEAM={team}")
    else:
        print(f"TEAM: value not in expected form; using default {DEFAULT_TEAM}")


def section_kubectl(team: str) -> dict[str, list[str]]:
    print("== kubectl")
    print("-- namespaces")
    show(["kubectl", "get", "namespaces", "-o", "name"])
    namespaces = [f"{team}-{suffix}" for suffix in ("staging", "prod", "jobs", "platform", "ci")]
    services: dict[str, list[str]] = {}
    for ns in namespaces:
        print(f"-- {ns}")
        print("auth can-i --list:")
        show(["kubectl", "auth", "can-i", "--list", "-n", ns])
        print("resources:")
        names: list[str] = []
        for kind in ("services", "serviceaccounts", "secrets", "configmaps", "ingresses"):
            out, err = capture(["kubectl", "get", kind, "-n", ns, "-o", "name"])
            print(f"{kind}: {err}" if out is None else f"{kind}: {' '.join(out.split()) or '(none)'}")
            names.extend((out or "").split())
        services[ns] = [name.split("/", 1)[1] for name in names if name.startswith("service/")]
        for name in names:
            if name.startswith(("secret/", "configmap/")):
                print(f"  {name} {data_keys(name, ns)}")
    platform = f"{team}-platform"
    for name in ("configmap/team-dags", "configmap/team-code"):
        print(f"-- {platform} {name} {data_keys(name, platform)}")
    for ns in (f"{team}-prod", f"{team}-staging"):
        out, err = capture(
            ["kubectl", "get", "service/promiseops-metrics", "-n", ns, "-o", f"go-template={SVC_TEMPLATE}"]
        )
        print(f"-- {ns} service/promiseops-metrics {err if out is None else out.strip()}")
    print(f"-- {platform} service ports")
    show(
        [
            "kubectl",
            "get",
            "svc",
            "-n",
            platform,
            "-o",
            f"custom-columns={SVC_COLUMNS}",
            "--no-headers",
        ]
    )
    return services


def service_ports(ns: str) -> dict[str, str]:
    """Map service name to its first port, using names and ports only."""
    out, _ = capture(
        ["kubectl", "get", "svc", "-n", ns, "-o", f"custom-columns={SVC_COLUMNS}", "--no-headers"]
    )
    ports: dict[str, str] = {}
    for line in (out or "").splitlines():
        fields = line.split()
        if len(fields) >= 3:
            ports[fields[0]] = fields[2].split(",")[0]
    return ports


# Key names and type only: the go-template never touches .data values.
KEYS_TEMPLATE = (
    "type={{if .type}}{{.type}}{{else}}-{{end}} keys="
    "{{range $k, $v := .data}}{{$k}},{{end}}{{range $k, $v := .binaryData}}{{$k}},{{end}}"
)


SVC_TEMPLATE = (
    "clusterIP={{.spec.clusterIP}} selector={{range $k, $v := .spec.selector}}{{$k}}={{$v}},{{end}} "
    "ports={{range .spec.ports}}{{.name}}:{{.port}}->{{.targetPort}},{{end}}"
)


def data_keys(name: str, ns: str) -> str:
    """'type=... keys=a,b,' for a secret or configmap, without any value."""
    out, err = capture(["kubectl", "get", name, "-n", ns, "-o", f"go-template={KEYS_TEMPLATE}"])
    return err if out is None else out.strip()


def section_helm(team: str) -> None:
    print("== helm")
    if shutil.which("helm") is None:
        print("helm: not installed, skipped")
        return
    show(["helm", "version", "--short"])
    for suffix in ("staging", "prod"):
        ns = f"{team}-{suffix}"
        print(f"-- helm list -n {ns}")
        show(["helm", "list", "-n", ns])


def probe_feed(base: str) -> str:
    """Unauthenticated GET of base/feed. Return the status or exception class name; never the body."""
    request = urllib.request.Request(f"{base}/feed", method="GET")
    try:
        response = urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S)
    except urllib.error.HTTPError as exc:
        exc.close()
        return f"HTTP {exc.code}"
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        return type(exc).__name__
    try:
        return f"HTTP {response.status}"
    finally:
        response.close()


def section_gateways(services: dict[str, list[str]]) -> None:
    print("== gateway reachability")
    bases: set[str] = set()
    for name, value in os.environ.items():
        if ("GATEWAY" in name or "FEED" in name) and value.startswith(("http://", "https://")):
            ep = endpoint(value)
            if not ep.startswith("("):
                bases.add(ep)
    for ns, names in services.items():
        matched = [name for name in names if SERVICE_NAME_RE.search(name)]
        if not matched:
            continue
        ports = service_ports(ns)
        for name in matched:
            port = ports.get(name, "<none>")
            if port == "<none>":
                print(f"{ns}/{name}: no port found, skipped")
                continue
            bases.add(f"http://{name}.{ns}.svc.cluster.local:{port}")
    if not bases:
        print("no candidates found")
        return
    for base in sorted(bases):
        print(f"{base} -> {probe_feed(base)}")


def main() -> int:
    team, team_valid = team_from_env()
    services: dict[str, list[str]] = {}
    try:
        section_env(team, team_valid)
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        print(f"unavailable: {type(exc).__name__}")
    try:
        services = section_kubectl(team)
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        print(f"unavailable: {type(exc).__name__}")
    try:
        section_helm(team)
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        print(f"unavailable: {type(exc).__name__}")
    try:
        section_gateways(services)
    except Exception as exc:  # noqa: BLE001 - the probe must never raise
        print(f"unavailable: {type(exc).__name__}")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
