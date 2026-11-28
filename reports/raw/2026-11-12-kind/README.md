# Local kind drills of the chart and deploy jobs (2026-11-12)

Not graded platform evidence: a local cluster, to test the chart and `ci/deploy.py` before they run on the platform.

- Cluster: kind v0.29.0 (Kubernetes v1.33.1), metrics-server v0.7.2 (`--kubelet-insecure-tls`), one node.
- Image: built from `requirements.lock` (hash-checked) on `python:3.12-slim`, because the staff base images need registry
  access; the locally trained bundle `logistic_regression-f186eeb748d7` baked in at `/opt/promiseops/release`.
  Two variants (v1 `sha256:7c3db762…`, v2 `sha256:d5b27ca3…`) pushed to a local registry so the chart gets real digests.
- Secrets `runtime-config` and `registry-pull` hold local test values; the database is the local feed copy (96,393 orders).
- Load: `acceptance/load.py` run as a pod inside the cluster against `promiseops-api.g01-prod.svc`.

| File | What |
|---|---|
| `load-a-10rps-180s.json` | 3 min at 10 rps, 2 replicas: 1800/1800 200, p95 17.6 ms |
| `load-b-drill-10rps-240s.json`, `drill-b-events.txt` | 4 min at 10 rps while a pod is deleted (t=40 s), v2 is deployed (t=90 s) and v1 is restored by digest (t=170 s): 2400/2400 200 |
| `load-c-50rps-150s.json` | 50 rps for 150 s: 7500/7500 200, p95 17.1 ms |
| `hpa-watch.log` | HPA every 10 s: 2 → 3 at 17:20:23 (CPU 101 % of target), back to 2 at 17:24:35 |
