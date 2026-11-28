# Interfaces between the parts

What the data, model, pipeline and serving parts share. The staff-supplied public contract is
[CONTRACTS.md](CONTRACTS.md); this file describes how the team's code implements it and what each part may rely on.
Questions that still need an answer from staff are listed in section 9.

## 1. Database tables

Created by [sql/001_initial_schema.sql](../sql/001_initial_schema.sql) (data part owns the schema), except
`predictions`, which the API creates itself.

| Table | Primary key | Meaning | Written by |
|---|---|---|---|
| `customers` | `customer_id` | `customer_state` (two uppercase letters) | `ingest_batch` |
| `sellers` | `seller_id` | `seller_state` | `ingest_batch` |
| `products` | `product_id` | `category`, `weight_g` | `ingest_batch` |
| `orders` | `order_id` | `customer_id`, `approved_at` (timestamptz), `promised_date` (date, not before the local approval date) | `ingest_batch` (orders batches) |
| `items` | `order_id`, `item_id` | `product_id`, `seller_id`, `price`, `freight` | `ingest_batch` |
| `payments` | `order_id`, `sequence` | `payment_type`, `installments`, `value` | `ingest_batch` |
| `outcomes` | `order_id` | `delivered_at`, `available_at` (when the label became known; not before delivery) | `ingest_batch` (outcomes batches) |
| `ingestion_receipts` | `batch_id` | `payload_sha256`, `kind`, `available_at`, `ingested_at`; inserted in the same transaction as the rows | `ingest_batch` |
| `ingestion_quarantine` | `quarantine_id` (identity) | `batch_id` (nullable), `payload` (jsonb, original), `rejection_reason`, `rejected_at`; written in a separate transaction; may hold private source data, restrict access | `ingest_batch` on `BatchRejected` |
| `predictions` | `request_id` | one stored answer per request, see below | API (`/predict`) |

Source rows are immutable; money and weight columns are `double precision`. Rows are only added by ingestion.
Readers (features, cohorts, API) never write to the source tables.

### `predictions` ([src/promiseops/api/store.py](../src/promiseops/api/store.py))

Created with `CREATE TABLE IF NOT EXISTS` when the API starts (or on the first request if the database was down at
startup). The API's database role needs permission to create tables in its schema.

| Column | Type | Meaning |
|---|---|---|
| `request_id` | text, PK | Client request id, or a generated hex id; repeated id returns the stored answer |
| `order_id` | text | Scored order; reusing the request id for another order returns 409 |
| `response_json` | text | Exact response body, returned verbatim on replay (TEXT, not JSONB, so bytes do not change) |
| `model_version` | text | Release `model_version` that produced the score |
| `model_sha256` | text | SHA256 of that model file |
| `risk_probability` | double precision | Score in [0, 1] |
| `as_of` | timestamptz | Company clock used for this score |
| `source` | text, default `api` | `api` or `batch`; `api` by the API, `batch` by `promiseops score` (section 6a) |
| `created_at` | timestamptz, default now | Insert time |

Monitoring ([monitor.py](../src/promiseops/monitor.py)) reads this table together with `outcomes`. It takes one
prediction per order (the latest with `as_of` in the 60 days before the monitoring `as_of`) and labels it only with
outcomes available by that `as_of`.

## 2. The "released order" rule

Defined in [promiseops.data.features](../src/promiseops/data/features.py): an order is available for
prediction once **`approved_at <= as_of`** (predict at approval). A batch's `available_at` only orders ingestion and
replay; it never hides an already approved order. Labels (`labeled=True`) additionally need
`outcomes.available_at <= as_of`. The API's 404 check (`order_is_released`) uses the same rule, and so must the
scoring job and the monitor.

## 3. Data layer functions

```python
from promiseops.data import BatchRejected, build_features, ingest_batch, FEATURE_COLUMNS

build_features(connection, order_ids, *, as_of: str, labeled: bool = False) -> pandas.DataFrame
ingest_batch(connection, payload, *, as_of: str, expected_sha256: str) -> dict
```

`build_features`:

- `connection` is an Engine or an open Connection; any number of ids is accepted (chunked internally at 20,000).
- Returns one row per known order, in first-occurrence order of `order_ids`, duplicates dropped; unknown or
  unreleased ids are simply absent. Columns: `order_id`, the 15 `FEATURE_COLUMNS`, and `late_label` when `labeled=True`.
- `labeled=True` keeps only orders whose outcome is available by `as_of`; `late_label` is
  `local_date(delivered_at, America/Sao_Paulo) > promised_date`.
- Items and payments are aggregated separately (no join fan-out); money and weight are summed as `numeric` so
  parallel plans cannot change the result.
- `as_of` must carry an offset (`instant()` raises `ValueError` otherwise).

`FEATURE_COLUMNS`: `item_count`, `seller_count`, `total_price`, `total_freight`, `total_weight_g`, `payment_total`,
`max_installments`, `promise_days`, `approval_hour`, `approval_weekday`, `interstate_fraction`, `customer_state`,
`primary_seller_state`, `primary_category`, `primary_payment_type`. Same list as [contracts/features.json](../contracts/features.json);
its SHA256 is stored in every release record and checked when a bundle is loaded.

`ingest_batch`:

- `payload`: bytes, str, dict or `Batch`; `expected_sha256` is the manifest's `payload_sha256`; `as_of` is the
  publication cutoff (a batch with `available_at > as_of` is rejected as future publication). Pass an Engine or a
  Connection with no open transaction (otherwise `RuntimeError`).
- Success returns the receipt dict (`batch_id`, `payload_sha256`, `kind`, `available_at`, `ingested_at`). An exact replay
  (same `batch_id`, same payload hash, same kind) returns the existing receipt and writes nothing.
- Bad data raises `BatchRejected(reason)` (a `ValueError`; `.reason` is one line, no SQL or row values) after the
  original payload and the reason are written to `ingestion_quarantine`. Rejected causes: checksum mismatch, schema
  errors (pydantic), duplicate or missing keys, incomplete orders, future publication, `batch_id` reused with other
  content, order already committed, and database `IntegrityError`/`DataError`.
- Everything else (lost connection, missing table, lock timeout, any other exception) propagates unchanged and is
  **not** quarantined; the caller retries the same call. If the quarantine write itself fails, `BatchRejected` is
  still raised with a note.
- Transaction and per-`batch_id` advisory lock: a failed attempt leaves no rows and no receipt.

## 4. Model bundle ([src/promiseops/bundle.py](../src/promiseops/bundle.py))

A bundle is a directory with two files:

| File | Content |
|---|---|
| `model.joblib` | The fitted scikit-learn `Pipeline` (preprocessing + estimator), written atomically |
| `release.json` | The model record, sorted keys, written atomically after the model |

`release.json` keys written by `build_release` + `save_bundle`: `schema_version` ("1.0"), `approach`, `source_commit`,
`created_at`, `software` (python and package versions), `features`, `feature_contract_sha256`, `batch_schema_version`,
`dataset` (`batches`, `receipts_sha256`, `as_of`: identity of the receipts available by `as_of`), `cutoffs`
(`train_start`, `train_end`, `mature_cutoff`, `validation_end`, `as_of`, UTC ISO), `label_cutoff` (`train`, `evaluation`),
`maturity_days`, `train` and `validation` (`n`, `late`, `prevalence`, `cohort_hash`), `metrics` (per model: baseline and both
approaches), `gate` (`decision`, `gates`, `thresholds`, `champion_version`, `candidate`, `champion`, `cohort_hash`),
`model_sha256`, `model_version`.

- `model_version` = `<approach>-<first 12 hex of model_sha256>`, e.g. `logistic_regression-ed82c881a975`.
  Identical code and data can give a different version unless BLAS is single-threaded (the reproducibility drill is
  indexed in [reports/evidence.md](../reports/evidence.md)). The released bundle is always the artifact the worker
  produced, never a rebuild.
- Verification before unpickling: `verify_bundle` re-hashes `model.joblib` and compares it with `release.json`
  `model_sha256`, and checks `feature_contract_sha256` against the current `FEATURE_COLUMNS`; a mismatch raises
  `BundleIntegrityError`. `load_bundle` only calls `joblib.load` after that.
- The API adapter ([api/bundle.py](../src/promiseops/api/bundle.py)) additionally requires a non-empty `model_version`,
  `model_sha256` and unique `features`, and a model with `predict_proba` and class 1. Any problem logs a fixed reason
  and the service starts without a model (`/readyz` 503, `/predict` 503).
- No MLflow access is needed to serve. The API never resolves an MLflow alias; tracking registers versions without
  setting any alias.
- Release route: a reviewer picks an MLflow model version whose gate decision is `accept`, commits its `model.joblib` and
  `release.json` under `release/` in a merge request to `main` (the merger approves), and the app image `COPY`s them to
  `/opt/promiseops/release`. The worker image is built from that app digest, so the served bundle is also the incumbent
  the next candidate must beat. Steps: [runbook](../reports/runbook.md) §8 step 0.

## 5. Environment variables by component

| Variable | Used by | Meaning |
|---|---|---|
| `PROMISEOPS_DATABASE_URL` | API, worker, `scripts/load_feed.py`, notebooks | PostgreSQL URL; `postgres://` and `postgresql://` are mapped to `postgresql+psycopg://` |
| `PROMISEOPS_TEST_DATABASE_URL` | tests | Test database; each test makes and drops its own schema; unset skips DB tests |
| `PROMISEOPS_API_KEY` | API (and `acceptance/*`) | Expected `X-API-Key`; if empty every protected call is 401 |
| `PROMISEOPS_RELEASE_DIR` | API, `promiseops score` | Bundle directory; default `/opt/promiseops/release` |
| `PROMISEOPS_AS_OF` | API, `promiseops score` | Fixed company clock (ISO with offset); empty means wall clock; invalid value stops startup. Unset in staging and prod |
| `MLFLOW_TRACKING_URI` | worker (when logging) | Tracking server; local runs can use `sqlite:///artifacts/mlflow.db` |
| `CI_COMMIT_SHA` | worker | Source commit of the image; 40 lowercase hex required unless `--skip-mlflow` |
| `PROMISEOPS_ARTIFACTS` | worker | Writable output directory; default `/tmp/artifacts` |
| `PROMISEOPS_RELEASE` | worker | Summary JSON path; default `$PROMISEOPS_ARTIFACTS/release.json` |
| `PROMISEOPS_INCUMBENT` | worker | Trusted champion bundle; default `/opt/promiseops/release`; absent means the constant baseline is the champion |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` | worker, API | Set to 1 in the images; set them locally for reproducible model bytes |
| `PROMISEOPS_DEV_PG_CONTAINER`, `_PORT`, `_PASSWORD` | local only | Names and password used in the Docker/psql commands of the README |
| `PROMISEOPS_FEED_DIR` | none in code | Present in `.env.example` as a convention; the loader takes the directory as an argument |
| `COMPANY_GATEWAY_URL`, `COMPANY_FEED_KEY` | DAGs | Gateway base URL and bearer key; set by staff in the team Airflow, local values only in `.env` (section 8) |

In the cluster the dispatcher sets the worker variables and staff-provided secrets set the API's; `.env` is for local use.

Company clock: the API uses the wall clock, so every 2018 order counts as released. The daily scoring CronJob runs
`promiseops score --as-of data --window-hours 336`, which takes the clock from the feed (section 6a) and so scores the
newest orders. Scoring and monitoring runs for a chosen moment pass an explicit `as_of` (`score-prod` with
`SCORE_AS_OF`, the monitoring DAG with `conf` `as_of`).

## 6. API ([src/promiseops/api/app.py](../src/promiseops/api/app.py))

Start: `uvicorn promiseops.api:create_app --factory` (the image listens on 8080). Header `X-API-Key`, compared in
constant time. Errors are `{"detail": ...}`; no SQL text, secrets or exception messages are returned.

| Endpoint | Auth | Responses |
|---|---|---|
| `GET /healthz` | none | 200 `{"status":"ok"}` while the process lives |
| `GET /readyz` | none | 200 `{"status":"ready"}` only with a verified loaded bundle and a reachable database (`SELECT 1`, 2 s timeout); else 503 `{"status":"not ready"}` |
| `GET /metrics` | key | 200 Prometheus text; 401 without a valid key |
| `POST /predict` | key | body `{"order_id": str, "request_id": str (optional)}` |

`POST /predict` status codes:

| Code | When |
|---|---|
| 200 | `{order_id, request_id, risk_probability, model_version}`; same `request_id` and order returns the stored body, also after a model change or on a pod without a valid model |
| 401 | missing or wrong key (also when no key is configured) |
| 404 | order unknown or not released at the company `as_of` (`approved_at <= as_of`) |
| 409 | `request_id` already used for another order |
| 422 | invalid body |
| 503 | no database (`database unavailable`), database error, or no valid bundle (`model unavailable`; only for a new request id) |
| 500 | unexpected error, generic body `internal error`; logged by class name only |

Metrics (labels are bounded: route template or `unmatched`, status code, model version):
`promiseops_requests_total{route,status}`, `promiseops_request_duration_seconds{route}` (histogram),
`promiseops_ready` (0/1), `promiseops_model_info{model_version}`. Feature-name labels are not used.
Logs are structured and carry the request id and model version on predictions.

Scraping: staff own the headless Service `promiseops-metrics` in `g01-prod` (selector `app=promiseops`, port 8080).
The Helm chart labels the API pods to match and does not create that Service. The Prometheus job `g01-production`
scrapes both prod pods and sends the `PROMISEOPS_API_KEY` from `runtime-config` as `X-API-Key`. The Grafana dashboard
and alerts are described in [deploy/grafana/README.md](../deploy/grafana/README.md).

Public hosts: `https://g01-staging.mlops.qbootcamp.ir` and `https://g01-prod.mlops.qbootcamp.ir`. The chart creates the
Service `promiseops` they route to (`ingressService` values). Details and symptoms:
[runbook §8](../reports/runbook.md#8-deploy-and-roll-back). Smoke checks, load tests and scoring run inside the namespaces.

### 6a. Batch scoring

([src/promiseops/scoring.py](../src/promiseops/scoring.py), [cli.py](../src/promiseops/cli.py))

`promiseops score [--as-of ISO|data] [--window-hours 24] [--release-dir PATH] [--output PATH]`. Needs
`PROMISEOPS_DATABASE_URL`; `as_of` defaults to `PROMISEOPS_AS_OF`, else the current time. `--as-of data` uses the data
clock: `max(available_at)` over the `orders` rows of `ingestion_receipts`, i.e. the newest orders batch released. It
exits 2 when no orders receipt exists. The prod CronJob runs `--as-of data --window-hours 336`. Exit codes: 0 ok, 2 bad
arguments or no database URL, 3 no valid bundle, 1 scoring failed. Logs (JSON) go to stderr, the result is one JSON
line on stdout.

- Cohort: orders with `as_of - window < approved_at <= as_of`, i.e. newly released orders only (the daily run does not
  count historical orders again). Cohort `hash` is the SHA256 of the sorted order ids joined by newline.
- Output: `schema_version` ("1.0"), `as_of`, `window_start`, `cohort` {`rule`, `size`, `hash`}, `model_version`,
  `model_sha256`, `scored` (N), `k` = ceil(0.1 N) (0 when N = 0), `top` = k items `{rank, order_id,
  risk_probability}` sorted by risk descending, ties by order id ascending. An empty cohort is a valid result.
- Storage: each score is saved in `predictions` with `source = 'batch'`, `request_id = "batch-" +
  sha256("<model_sha256>|<as_of UTC ISO>|<order_id>")[:40]` and the API's response body, so a re-run with the same
  model and `as_of` inserts nothing new.

## 7. Worker ([src/promiseops/worker.py](../src/promiseops/worker.py))

```
python -m promiseops.worker --mode {train,monitor-train} --train-end T --validation-end V --as-of A [--skip-mlflow]
```

`T`, `V`, `A` are ISO timestamps with offset and must satisfy `T < V <= A`. `--skip-mlflow` is for local runs only; the
dispatcher never passes it. `train` fits the baseline and both approaches on mature labels (training labels known by `T`,
orders approved at least 30 days before `T`, from 2017-01-01), picks the approach with the best validation PR-AUC, scores it and the champion
(the incumbent bundle, or the baseline) on identical validation orders, applies the gates (recall@10% not lower; PR-AUC
at most 0.02 lower; Brier at most 0.005 higher), writes `candidate/` (bundle) under `PROMISEOPS_ARTIFACTS`, logs it to
MLflow and registers it (version only, no alias) when the decision is `accept`. It never deploys.

| Exit code | `status` in the summary | Meaning |
|---|---|---|
| 0 | `completed` | Candidate built; `decision` is `accept` or `reject` (both are valid outcomes) |
| 2 | `invalid_environment` | `CI_COMMIT_SHA` is not 40 lowercase hex (checked only without `--skip-mlflow`; both modes) |
| 3 | `insufficient_cohort` | Train or validation cohort too small or single-class (also when `monitor-train` recommended a fit); no metrics are invented |
| other | `failed` | Summary holds only `error` (exception class name); the exception is re-raised. A missing `PROMISEOPS_DATABASE_URL` exits with a message and no summary |

Invalid cutoff order raises `ValueError`, so it ends as `failed`. The summary (`PROMISEOPS_RELEASE`) holds `mode`,
`status`, `started_at`, `finished_at`, the three cutoffs, `source_commit`, `model_version`, `model_sha256`, `approach`,
`decision`, `gates`, `champion_version`, `validation`, `candidate_metrics`, `champion_metrics`, `bundle_dir`, `mlflow`.
Stdout prints one JSON line with `mode`, `status`, `model_version`, `decision`.

`monitor-train` first builds and persists the monitoring report, then fits only if it recommends retraining. The incumbent
bundle (`PROMISEOPS_INCUMBENT`, copied and verified) is the reference: its `cutoffs` give the reference feature period
(orders approved after `train_end` up to `validation_end`) and `gate.candidate` the recorded validation metrics. Without
an incumbent the report has `status: no_reference` and recommends nothing. The report is written to
`$PROMISEOPS_ARTIFACTS/report.json` and, unless `--skip-mlflow`, logged as its own run in the experiment (tags `mode=monitor`,
`retrain_recommended`, `retrain_status`, `source_commit`, `reasons`, `model_version`; param `as_of`; metrics `drift.<window>.<feature>`,
`labels.*`; artifact `report.json`). If recommended, the train path above runs with the same cutoffs (a `candidate/` bundle, an
MLflow candidate run, registration only on `accept`); the monitor run's `retrain_status` tag goes `pending` -> `retrained`
(also `insufficient_cohort`, `failed`) and `training_run_id` is added. Insufficient data is not an error: exit 0, status
`no_retrain`. Summary `status`: `no_retrain`, `retrained` (exit 0), `insufficient_cohort` (3, fit recommended but cohort too small),
`invalid_environment` (2). It adds `report_path`, `report_status`, `retrain_recommended`, `reasons`, `notes`, `training` (the train summary) to
the usual fields. Neither mode promotes or deploys.

Report top-level keys: `schema_version`, `as_of`, `status` (`ok` or `no_reference`), `model_version`, `drift`, `labels`, `sufficient`,
`retrain_recommended`, `reasons`, `notes`. Drift: PSI (numeric) or TVD (categorical) per feature and per seven-day window (two
nonoverlapping windows ending at `as_of`), threshold 0.2 (value >= 0.2 is a review case), at least 100 unique orders per window,
`persistent` = features at or above the threshold in both windows. Labels: unique mature orders in the 60-day retention
window (calendar days), at least 100 and both classes, recall@10%, AP, Brier, reference values and deltas. Retrain reasons (each with counts):
persistent drift, recall@10% below 0.10, recall below 80% of the reference, AP more than 0.05 below, Brier more than 0.02 above. All need sufficient
labels; otherwise `notes` says why retraining is suppressed.

MLflow naming ([tracking.py](../src/promiseops/tracking.py)): experiment and registered model `promiseops-late-delivery`;
the bundle is logged under artifact path `bundle`; run params, tags and metrics are derived from `release.json`.

## 8. Airflow and gateway wiring

Staff set four environment variables in the team Airflow. CI cannot read their values.

- `COMPANY_GATEWAY_URL`: company gateway base URL.
- `COMPANY_FEED_KEY` (secret): bearer key for the gateway.
- `PROMISEOPS_DATABASE_URL`: team PostgreSQL URL.
- `MLFLOW_TRACKING_URI`: `http://mlflow:5000` (team MLflow).

The DAG `promiseops_platform_check` verifies them: the variables are set, gateway `GET /feed` returns 200, the database
answers `SELECT 1` and MLflow `/health` returns 200. The Airflow image has `sqlalchemy`, `psycopg`, `pandas`,
`pydantic`, `sklearn`, `joblib` and `requests`, but no `mlflow` package, so DAGs use the MLflow REST API.

Training: the DAG sends `POST {COMPANY_GATEWAY_URL}/training` with `image` (worker `@sha256` digest), `source_commit`
(40 lowercase hex), `train_end < validation_end <= as_of`, and an optional `mode` (default `train`). The gateway creates
a Kueue Job in `g01-jobs` that runs `python -m promiseops.worker` with those arguments, limited to 2 CPU, 4 GiB and 30
minutes. The Job gets `PROMISEOPS_DATABASE_URL` and `MLFLOW_TRACKING_URI` injected and logs and registers its model in
MLflow. Gateway feed contract: [CONTRACTS.md](CONTRACTS.md).

The `202` body is `{"job": "<name>", "namespace": "g01-jobs", "status": "submitted-for-admission"}`. There is no
status endpoint and Airflow cannot read `g01-jobs`, so a DAG learns the outcome from MLflow: the worker's run ends
`FINISHED` (or `FAILED`), and an accepted candidate is registered just after the run closes. Job logs are available
through the manual CI job `inspect-own-namespaces`.

Cutoffs: DAG params (`train_end`, `validation_end`, `as_of`, and `feed_as_of` for a replay cutoff on `GET /feed`);
values given in the trigger's `conf` override them.

Publishing from CI: the job `airflow-sync` runs automatically on `main` after `build-worker-image`; a failure fails the
pipeline. It writes configmap `team-dags` (our `dags/*.py`; `promiseops_build.json` with `worker_image`, `source_commit`,
`pipeline_id`, `training_code_sha256` and `incumbent_model_version` (the `model_version` of `release/release.json`); the code as `promiseops.zip` with `promiseops/**/*.py` and the DDL
`sql/*.sql`; and `.airflowignore` so the zip is not parsed as a DAG) and configmap `team-code` (`promiseops.zip`). It keeps
the staff keys `README` and `__init__.py`, writes with `kubectl replace` and re-reads every key's sha256. The job
refuses to overwrite DAGs published by a newer pipeline.

`team-dags` is mounted at `/opt/airflow/dags`. `/opt/airflow/team-code` is on `sys.path` and holds one directory,
`promiseops/`: staff mount `team-code` as the package itself, so its keys are flat modules of `promiseops` and cannot
carry `promiseops.data` or `promiseops.model`. DAGs therefore load the zip shipped next to them, and it must come first
on `sys.path` before anything imports `promiseops` (open question 4).

DAGs:

| DAG | Schedule | Purpose |
|---|---|---|
| `promiseops_ingestion` | `@daily` | Ingest the company feed through the gateway |
| `promiseops_training` | every 30 minutes | Queue a worker training Job once per `training_code_sha256`; param `force` |
| `promiseops_monitoring` | daily | Run the worker with `mode=monitor-train` once per incumbent model and `as_of`; `conf` `as_of` overrides the default; param `force` (default false) |
| `promiseops_e2e_test` | manual | End-to-end test of feed, schema and training |
| `promiseops_platform_check` | manual | Check the four variables, gateway, database and MLflow |

Monitoring idempotence: the first task of `promiseops_monitoring` skips the run when MLflow already holds a monitor run
of the same incumbent model (run tag `model_version` = `incumbent_model_version` of `promiseops_build.json`; build files
without that key fall back to `source_commit`) and the same `as_of`, finished or running for less than the sensor
timeout (3 h); the submit, wait and summarize tasks are then skipped. `force=true` monitors anyway.

Training automation: `training_code_sha256` hashes everything that changes a trained model (`data/`, `model/`, `bundle`,
`tracking`, `worker`, `contracts`, `db`, `monitor`, `sql/*.sql`, both lock files). The first task of `promiseops_training`
skips the run when MLflow already holds a run (running, finished or failed) tagged with that hash and the same cutoffs.
Training therefore happens once per code change, and docs-only merges do not retrain. `force=true` trains anyway. A
gateway 4xx other than 429 fails without retry.

Writing a DAG for the team Airflow (see `dags/promiseops_e2e_test.py`):

1. One flat file in `dags/`; names starting with `_` or `.` are not published. Airflow 3 imports (`from airflow.sdk import dag, task`).
2. Gateway: `COMPANY_GATEWAY_URL` with `Authorization: Bearer $COMPANY_FEED_KEY`.
3. Worker image and commit: read `promiseops_build.json` next to the DAG file; never hard-code them.
4. Team code: put the `promiseops.zip` found next to the DAG (or on `sys.path`) at the front of `sys.path`, then import
   `promiseops.*` inside the task.
5. MLflow: REST calls to `MLFLOW_TRACKING_URI` (`/api/2.0/mlflow/...`); `model-versions/search` is GET,
   `model-versions/update` is PATCH, and `experiments/get-by-name` answers 404 until the first run creates the experiment.
6. Training runs are capped at 30 minutes; reuse the same `request_id` on retries (hash of the DagRun ID). Wait on the
   MLflow run (finished, and registered when accepted), not on a fixed sleep.
7. Bad data (`BatchRejected`) fails the task without retry (`AirflowFailException`); a retry would only quarantine it again.
8. After merging to `main`, `airflow-sync` publishes the DAG; it appears within about a minute.

Test runs: DAG `promiseops_e2e_test` (tags `promiseops`, `e2e`, `test`) applies the schema from the zip (idempotent,
`IF NOT EXISTS`), ingests the feed through the gateway, queues
training with request id `test-<hash of the DAG run id>`, waits until the worker's MLflow run of that commit is finished
(and its version registered, when the gate accepts), and tags the run and the version `e2e=test` (version description
"e2e test run ...; not for release"). It skips runs already claimed by another DAG run (`airflow_run_id` tag).

## 9. Open questions

Questions that staff still need to answer.

1. Runtime service account: pods run as the namespace `default`. The staff admission policy `promiseops-pods` forbids
   projected service-account tokens, so every pod sets `automountServiceAccountToken: false`. Is a dedicated account
   expected?
2. `predictions` DDL: the API creates the table at startup, which works on the platform. If staff restrict the API's
   database role to INSERT/SELECT, the DDL must move into `sql/` (data owner) first.
3. Quarantine retention: `ingestion_quarantine` keeps rejected payloads (possibly private order data) indefinitely. The
   team proposes 30 days and read access for the data owner only.
4. `team-code` layout: is `kubectl replace` from CI the intended upload command, and may `team-code` (mounted as the flat
   package `/opt/airflow/team-code/promiseops/`) hold subpackages? Until then the zip also ships in `team-dags`.
5. ID charset (test X1, strict xfail): `SAFE_ID` in `contracts.py` (staff file) also allows `:`, while CONTRACTS.md says
   `[A-Za-z0-9][A-Za-z0-9_.-]*`. Which is authoritative?
