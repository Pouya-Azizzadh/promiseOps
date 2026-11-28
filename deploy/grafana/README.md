# Grafana: dashboard and alerts

The files target the team Grafana (https://g01-grafana.mlops.qbootcamp.ir, folder `PromiseOps`) and the datasource
`Team Prometheus` (uid `PBAB629F371D08AFE`). Every query is filtered on the staff scrape job `g01-production`, which
reads `/metrics` of the prod API pods through the staff headless Service `promiseops-metrics`.

| File | What | Apply with |
|---|---|---|
| `dashboard.json` | "PromiseOps API": request rate by route, p95 latency (500 ms line), 5xx ratio, ready replicas, served model version, scrape targets up | `POST /api/dashboards/db` with `{"dashboard": <file>, "folderUid": "promiseops", "overwrite": true}` |
| `alert-rules.json` | Rule group `promiseops-api`, evaluated every 10 s. "fewer than 2 ready replicas in production" fires at once, for example during a pod deletion, and clears when the replacement is ready. "p95 latency above 0.5 s" fires when `/predict` p95 stays above 0.5 s for 1 minute | `POST /api/v1/provisioning/alert-rules` per rule, then `PUT /api/v1/provisioning/folder/promiseops/rule-groups/promiseops-api` with `interval` 10 |

Prometheus keeps 2 days of data. Record alert and load evidence the day it happens, in
[reports/evidence.md](../../reports/evidence.md).
