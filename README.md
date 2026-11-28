# PromiseOps

PromiseOps estimates, at the moment an order is approved, the probability that it will be delivered after the
promised date, so that operations can follow up on the riskiest 10% of orders first. This repository holds
everything the team owns for that service: ingestion of the published order feed into PostgreSQL, shared
leakage-safe features, model training with candidate/champion gates, an immutable model bundle, a queued
training worker, a key-protected prediction API, the Helm chart, and the CI/CD pipeline that builds, deploys and
operates it. The original course brief (Persian) is kept in [docs/COURSE_BRIEF.fa.md](docs/COURSE_BRIEF.fa.md).

The service runs in staging and production on the team platform. See [Status and limitations](#status-and-limitations).

## Repository map

| Path | What it holds |
|---|---|
| `src/promiseops/contracts.py` | Pydantic input contract (`Batch`, `PredictionRequest`/`Response`), `digest`, `instant` helpers |
| `src/promiseops/data/` | `ingest_batch` (atomic, idempotent, quarantine), `build_features`, validation, SQL constants |
| `src/promiseops/model/` | Temporal cohorts, baseline and two pipelines, metrics, gates (`train_candidate`, `compare_candidate`) |
| `src/promiseops/bundle.py` | Model bundle (`model.joblib` + `release.json`): build, save, verify, load |
| `src/promiseops/tracking.py` | Logs a candidate bundle to MLflow and registers it without any alias (worker image only) |
| `src/promiseops/worker.py` | `python -m promiseops.worker`: the entry point of the queued training Job |
| `src/promiseops/api/` | FastAPI app (`create_app`): settings, auth, bundle adapter, prediction store, metrics, logs |
| `src/promiseops/scoring.py`, `src/promiseops/cli.py` | Batch scoring and the `promiseops score` command |
| `src/promiseops/monitor.py` | Drift (PSI/TVD) and delayed-label monitoring report, retraining reasons |
| `release/` | The approved model bundle (`model.joblib`, `release.json`) that the app image serves |
| `sql/001_initial_schema.sql` | Source tables, receipts and quarantine (the API creates its own `predictions` table) |
| `scripts/load_feed.py` | Loads a downloaded feed directory into PostgreSQL in publication order |
| `dags/` | Airflow DAGs: `promiseops_ingestion`, `promiseops_training`, `promiseops_monitoring`, `promiseops_platform_check`, `promiseops_e2e_test` |
| `ci/` | CI scripts: `deploy.py`, `smoke.py`, `incluster.py`, `drill.py`, `airflow_sync.py`, `check_chart.py`, `probe_platform.py`, `registry_login.py` |
| `deploy/` | Helm chart (`deploy/chart/promiseops`), staging and prod values, Grafana dashboard and alert rules, staff notes |
| `Dockerfile`, `Dockerfile.worker`, `.gitlab-ci.yml` | Image builds and the pipeline |
| `contracts/`, `fixtures/` | Generated JSON schemas, feature list, synthetic fixtures supplied for the contract tests |
| `acceptance/` | `live_api.py` contract check and `load.py` load test against a running service |
| `tests/` | Unit and integration tests; `data_review/` and `model_review/` are the adversarial review suites |
| `notebooks/` | EDA and model-training notebooks backing the model card |
| `experiments/` | Read-only model experiments (validation/test splits, recency, tuning); not used by the pipeline |
| `docs/` | Interfaces, data quality, model decisions, experiment reports, course brief |
| `reports/` | Evidence index, model card, runbook, raw drill outputs |

## Quickstart (local development)

Requirements: Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), Docker.

```bash
# 1. Environment with hash-locked dependencies
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --require-hashes requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .   # editable; uv fetches the build backend
. .venv/bin/activate

# 2. Settings: copy the template, edit the password and the API key, export into the shell
cp .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"   # paste the output as PROMISEOPS_API_KEY in .env
set -a; . ./.env; set +a
```

Without a package index, install non-editable as CI does and reinstall after code changes:
`uv pip install --python .venv/bin/python --no-index --find-links wheelhouse --no-deps --no-build-isolation .`

`.env` is gitignored and nothing loads it automatically; run `set -a; . ./.env; set +a` in every new shell.
Use the `postgresql+psycopg://` driver in URLs (psycopg2 is not installed).

### Local PostgreSQL with two databases

One container, two databases: `promiseops_feed` (real feed, used by the API, worker and notebooks) and
`promiseops` (tests only; each test creates and drops its own schema).

```bash
docker run -d --name "$PROMISEOPS_DEV_PG_CONTAINER" -e POSTGRES_PASSWORD="$PROMISEOPS_DEV_PG_PASSWORD" \
  -p 127.0.0.1:"$PROMISEOPS_DEV_PG_PORT":5432 postgres:16
export PGPASSWORD="$PROMISEOPS_DEV_PG_PASSWORD"
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -c 'CREATE DATABASE promiseops_feed'
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -c 'CREATE DATABASE promiseops'
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -d promiseops_feed -f sql/001_initial_schema.sql
```

### Load the feed

Download `olist-course-data` from GitLab Deploy, Package Registry, extract `student-company-feed` into the
gitignored `data/` directory, then:

```bash
python scripts/load_feed.py data/student-company-feed                       # all 42 batches
python scripts/load_feed.py data/student-company-feed --as-of 2018-03-01T00:00:00Z   # optional replay cutoff
```

The full load reports 42 batches, 96,393 orders and 0 rejected. A rerun reports `replayed 42, new 0` and changes
no rows. Details and rejected-batch handling: [reports/runbook.md](reports/runbook.md).

### Tests

```bash
env -u PROMISEOPS_TEST_DATABASE_URL python -m pytest -q   # without a database: DB tests are skipped
python -m pytest -q                                      # with .env exported: PostgreSQL tests run too
```

The MLflow tests (`tests/test_tracking.py`, parts of `tests/test_worker.py`) need the tracking packages from
`requirements-tracking.lock`, which only the worker image installs.

### Train locally

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m promiseops.worker --mode train --train-end 2018-01-31T23:59:59-03:00 \
  --validation-end 2018-04-30T23:59:59-03:00 --as-of 2018-06-29T23:59:59-03:00 --skip-mlflow
```

The bundle goes to `$PROMISEOPS_ARTIFACTS/candidate/` and the summary to `$PROMISEOPS_RELEASE`.
Single-threaded BLAS gives byte-identical model files. `--skip-mlflow` is for local dry runs only.

### Run the API

```bash
export PROMISEOPS_RELEASE_DIR=artifacts/worker-run/candidate     # a directory with release.json + model.joblib
uvicorn promiseops.api:create_app --factory --host 127.0.0.1 --port 8080

curl -s localhost:8080/healthz
curl -s localhost:8080/readyz
curl -s -X POST localhost:8080/predict -H "X-API-Key: $PROMISEOPS_API_KEY" -H 'Content-Type: application/json' \
  -d '{"order_id":"<order_id>","request_id":"demo-1"}'
curl -s localhost:8080/metrics -H "X-API-Key: $PROMISEOPS_API_KEY"
```

`PROMISEOPS_AS_OF` (with offset) fixes the company clock; empty means wall clock. With the full feed loaded and
the wall clock, every loaded order counts as released. Endpoint contract: [docs/INTERFACES.md](docs/INTERFACES.md).

## CI jobs

`.gitlab-ci.yml` has the stages `test`, `build`, `publish`, `inspect` and `deploy`. Dependencies come from an
offline, hash-locked wheelhouse inside the CI toolbox image.

### Release flow

Every release goes through one pipeline on `main`, the only branch that deploys:

- Tests, lint and chart-lint, then the app and worker images, `airflow-sync` and `deploy-dry-run`.
- `deploy-staging` and `staging-smoke` (the contract check as a Job inside the namespace) run by themselves.
- `deploy-prod` is a manual job; pressing it is the production approval. It promotes the digest staging validated
  and refuses a different tree, then `prod-smoke` runs. The manual jobs `load-test-prod`, `score-prod`,
  `drill-prod` and `rollback-prod` are in the same pipeline.
- Model promotion: the approved MLflow bundle is committed under `release/` by an MR. The Dockerfile copies it into
  the app image, and the worker image is built from that app digest, so the served bundle is also the incumbent
  that the next candidate must beat.

Procedures: [runbook §8](reports/runbook.md#8-deploy-and-roll-back).

### Jobs

| Job | When | What it proves |
|---|---|---|
| `contracts` | every pipeline | Locked environment installs; the whole test suite passes without a database |
| `lint` | every pipeline | `ruff check` and `ruff format --check` pass for `src`, `ci`, `dags`, `tests`, `scripts` and `experiments` |
| `chart-lint` | every pipeline | `helm lint` and `helm template` pass for staging and prod values; `ci/check_chart.py` enforces digest pinning, limits, probes, HPA and the forbidden-kind list; no cluster access |
| `postgres-tests` | only if CI variable `PROMISEOPS_TEST_DATABASE_URL` is set | Ingestion, model and data-review suites pass against real PostgreSQL |
| `build-own-image` | `main` | App image builds offline and is pushed as `app:<commit>` (labelled with its commit); digest recorded in `build.json`; CI can list deployments in the prod namespace |
| `build-worker-image` | `main`, after the app image | Worker image (app digest + MLflow wheels) builds and is pushed as `worker:<commit>`; digest in `worker-build.json` |
| `airflow-sync` | `main`, automatic after the worker image | Writes our DAGs, build info and code zip to the Airflow configmaps and verifies every key by sha256 ([runbook §6](reports/runbook.md#6-publish-dags-and-code-to-airflow)) |
| `inspect-own-namespaces` | protected refs, manual, may fail | Lists deployments, replica sets, pods, services, HPAs, CronJobs and jobs with their images, recent events and Helm history for staging and prod, and pods and jobs in the jobs namespace |
| `probe-platform` | protected refs, manual, may fail | Lists platform names, permissions, resources and reachability without secret values (`ci/probe_platform.py`) |
| `deploy-dry-run` | `main` | `helm upgrade --dry-run=server` of this pipeline's app digest into staging; creates nothing |
| `deploy-staging`, `staging-smoke` | `main`, automatic | Atomic Helm deploy to staging, rollout and digest verified, then the staff contract check as a Job inside staging and against the public host |
| `deploy-prod`, `prod-smoke` | `main`, `deploy-prod` manual (the approval), then `prod-smoke` | Promotes the digest staging validated (refused if the tree differs), then the contract check inside prod and against the public host |
| `load-test-prod`, `score-prod` | `main`, manual | Staff load test with the HPA timeline (`LOAD_RPS`, `LOAD_SECONDS`, `LOAD_WATCH_AFTER`); one batch scoring run for a chosen `SCORE_AS_OF` |
| `drill-prod` | `main`, manual | Incident drill selected by `DRILL`: `delete-one-pod`, `delete-all-pods`, `failed-rollout`, `mlflow-down`, `version-replay` or `run-cronjob` ([runbook §8](reports/runbook.md#8-deploy-and-roll-back)) |
| `rollback-prod` | `main`, manual | Redeploys `ROLLBACK_DIGEST`, only a digest from the release's Helm history, then runs the contract smoke inside prod and against the public host ([runbook §8](reports/runbook.md#8-deploy-and-roll-back)) |

A green build proves a deployable image. Whether the model works in the cluster is proved by the smoke jobs, and
the SLO by the load test.

## Platform

| Namespace | Holds | CI (`deploy-g01`) access |
|---|---|---|
| `g01-platform` | PostgreSQL, Airflow 3.3.2, MLflow 3.17.2, Prometheus, Grafana 13.3 | only get/update/patch of configmaps `team-dags` and `team-code` |
| `g01-staging` | staging API (`promiseops-api`) | configmaps, secrets, services, pods, deployments, replicasets, HPAs, cronjobs, jobs |
| `g01-prod` | production API (2 to 3 replicas behind an HPA) and the daily scoring CronJob | same as staging |
| `g01-ci` | CI pods | n/a |
| `g01-jobs` | Kueue training Jobs | jobs; read pods and logs |

- UIs (GitLab sign-in): <https://g01-airflow.mlops.qbootcamp.ir>, <https://g01-mlflow.mlops.qbootcamp.ir>,
  <https://g01-grafana.mlops.qbootcamp.ir>.
- CI cannot list serviceaccounts. Helm v3.19.0 is in the CI toolbox image.
- Staff admission policy `promiseops-pods` forbids projected service-account tokens, so every pod sets
  `automountServiceAccountToken: false`.
- Prometheus job `g01-production` scrapes `promiseops-metrics.g01-prod.svc.cluster.local:8080/metrics` every 15 s
  (DNS A records of the staff-owned headless Service, selector `app=promiseops`) with an `X-API-Key` header;
  retention is 2 days. Grafana holds the dashboard `promiseops-api` and the alert rules (sources in `deploy/grafana/`).
- The company gateway address and feed key are set by staff in the team Airflow (`COMPANY_GATEWAY_URL`,
  `COMPANY_FEED_KEY`); CI cannot read them.
- DAGs and code reach Airflow through the two configmaps above, written by the CI job `airflow-sync`
  ([runbook §6](reports/runbook.md#6-publish-dags-and-code-to-airflow)). How to write a DAG for it:
  [INTERFACES.md §8](docs/INTERFACES.md#8-airflow-and-gateway-wiring).
- Public hosts: `https://g01-staging.mlops.qbootcamp.ir` and `https://g01-prod.mlops.qbootcamp.ir` reach the API through
  the staff Traefik ingress; `/healthz` and `/readyz` are open, `/predict` and `/metrics` need `X-API-Key`. Routing and
  404/503/502 symptoms: [runbook §8](reports/runbook.md#8-deploy-and-roll-back).
- Namespace quota: 20 Secrets, which limits Helm history ([runbook §8](reports/runbook.md#8-deploy-and-roll-back)).

## Status and limitations

Done: ingestion with quarantine and replay, shared features, two models plus baseline with gates, bundle with
integrity check, MLflow logging, queued training and monitoring on the platform, the API (`/predict`, `/healthz`,
`/readyz`, `/metrics`), batch scoring, the Helm chart, and the staging-to-production pipeline with digest promotion.
Production serves model v4 `logistic_regression-947c2e936b14`, the approved bundle. The load test at 10 rps for
3 minutes passed with p95 well under 500 ms, the HPA scales 2, 3, 2, three replicas saturate below 50 rps, the alerts
fire and clear, and rollback by digest works. Drilled on production: pod deletion, failed rollout (Helm rolls back by
itself), MLflow outage (the API keeps serving), rollback and roll forward, and `request_id` replay across a version
change. The daily scoring CronJob scores on the data clock. Numbers, digests and drill output:
[reports/evidence.md](reports/evidence.md).

Limitations and open items:

- Monitoring reads stored predictions, so it reports on orders only after a scoring run or API calls have stored them.
- The served model is the bundle committed under `release/`. A newer model revision from the model owners reaches
  production only through the promotion MR ([runbook §8](reports/runbook.md#8-deploy-and-roll-back)).
- At the default replay clock (`as_of` 2018-06-29) only 3 of 3,017 mature orders are late. The monitoring rule
  (`src/promiseops/monitor.py`) counts that as enough labels, so average precision (0.0041) is far below the validation
  reference and a retrain is recommended, although the top 10% holds 2 of the 3 late orders. The retrain reproduces the
  same bundle; nothing is promoted without the release MR. Since !65 the daily run monitors each incumbent model once
  per `as_of`, so new builds no longer register the same file again (MLflow versions 4, 6, 7 and 9 are such copies).
- The daily monitoring run of 2026-11-20 failed at `submit`: the company gateway answered HTTP 500 to
  `POST /training` on all three tries (ingestion's `GET /feed` worked the same night).
- Not yet drilled: bad feed batch on the platform, secret leak and escalation
  ([runbook §11](reports/runbook.md#11-incidents-recovery-and-escalation)).

## Documentation

| Document | Purpose |
|---|---|
| [docs/INTERFACES.md](docs/INTERFACES.md) | Shared contracts: tables, features, bundle, environment, API, worker, Airflow names |
| [reports/runbook.md](reports/runbook.md) | Operating procedures: local setup, feed, training, deploy, rollback, scoring, monitoring, incidents |
| [reports/evidence.md](reports/evidence.md) | Evidence index (commits, digests, commands, results) |
| [reports/model-card.md](reports/model-card.md) | Model scope, features, cohorts, metrics, limitations |
| [docs/CONTRACTS.md](docs/CONTRACTS.md) | Staff-supplied public contracts (feed, API, worker, gates) |
| [docs/DATA_QUALITY.md](docs/DATA_QUALITY.md), [docs/MODEL_DATA_DECISIONS.md](docs/MODEL_DATA_DECISIONS.md) | Data audit and modelling decisions |
| [docs/VAL_TEST_SPLIT_EXPERIMENT.md](docs/VAL_TEST_SPLIT_EXPERIMENT.md), [docs/MODEL_IMPROVEMENT_EXPERIMENTS.md](docs/MODEL_IMPROVEMENT_EXPERIMENTS.md) | Supplementary experiments (splits, recency, tuning, features); no pipeline change |
| [deploy/README.md](deploy/README.md), [deploy/WORKER.md](deploy/WORKER.md), [dags/README.md](dags/README.md) | Staff deployment, worker and DAG notes |
| [deploy/chart/promiseops/README.md](deploy/chart/promiseops/README.md) | Helm chart and its values |
| [deploy/grafana/README.md](deploy/grafana/README.md) | Grafana dashboard and alert rules |
| [docs/DATA_NOTICE.md](docs/DATA_NOTICE.md) | Dataset attribution and preparation |
| [docs/COURSE_BRIEF.fa.md](docs/COURSE_BRIEF.fa.md), [START_HERE.fa.md](START_HERE.fa.md), [docs/ASSESSMENT.fa.md](docs/ASSESSMENT.fa.md) | Course brief, starting guide and schedule (Persian) |
