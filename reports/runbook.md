# Operations handover

This runbook covers startup from a clean environment, ingestion retry and quarantine, model lineage and release,
staging and production deployment with human approval, rollback by digest, batch scoring, monitoring and
retraining, incident recovery, and escalation to staff. Proof for each procedure is in the
[evidence index](evidence.md).

Placeholders in angle brackets (`<password>`) are never committed; values live in `.env` (gitignored).

## 1. Local environment from scratch

Needs Linux, Python 3.12, uv and Docker. Full explanation in the [README](../README.md#quickstart-local-development).

```bash
uv venv --python 3.12 .venv
uv pip sync --python .venv/bin/python --require-hashes requirements.lock
uv pip install --python .venv/bin/python --no-deps -e .
. .venv/bin/activate
cp .env.example .env        # set PROMISEOPS_DEV_PG_PASSWORD (and the passwords inside the two URLs) and PROMISEOPS_API_KEY
set -a; . ./.env; set +a

docker run -d --name "$PROMISEOPS_DEV_PG_CONTAINER" -e POSTGRES_PASSWORD="$PROMISEOPS_DEV_PG_PASSWORD" \
  -p 127.0.0.1:"$PROMISEOPS_DEV_PG_PORT":5432 postgres:16
export PGPASSWORD="$PROMISEOPS_DEV_PG_PASSWORD"
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -c 'CREATE DATABASE promiseops_feed'
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -c 'CREATE DATABASE promiseops'
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -d promiseops_feed -f sql/001_initial_schema.sql

python -m pytest -q          # without a database: DB tests are skipped
python -m pytest -q          # with PROMISEOPS_TEST_DATABASE_URL exported by .env: all database tests run
```

The first run ends with passed and skipped tests. The second has no skips except the MLflow tests, which need the tracking packages of the worker image.

## 2. Feed load and replay

Download `olist-course-data` from GitLab Deploy, Package Registry; extract `student-company-feed` under `data/` (gitignored).

```bash
python scripts/load_feed.py data/student-company-feed
```

Expected JSON: `"batches": 42, "new": 42, "replayed": 0, "rejected": []`, exit code 0; about 18 s locally. Row counts:
96,393 orders and 96,393 outcomes, 42 receipts, 0 quarantine rows.

```bash
python scripts/load_feed.py data/student-company-feed        # replay: "new": 0, "replayed": 42, row counts unchanged
python scripts/load_feed.py data/student-company-feed --as-of 2018-03-01T00:00:00Z   # incremental: first 10 batches only
```

Verify counts:

```bash
psql -h 127.0.0.1 -p "$PROMISEOPS_DEV_PG_PORT" -U postgres -d promiseops_feed -c \
 "SELECT (SELECT count(*) FROM orders) orders, (SELECT count(*) FROM outcomes) outcomes,
         (SELECT count(*) FROM ingestion_receipts) receipts, (SELECT count(*) FROM ingestion_quarantine) quarantined"
```

The loader checks `file_sha256` and `payload_sha256` from `manifest.json` before ingesting; a tampered file stops with
`ValueError: file_sha256 mismatch` and nothing is written. Evidence: [evidence.md](evidence.md) rows "Full feed ingested
locally" and "Ingestion replay is a no-op"; raw output [drills D0-D3](raw/2026-11-12-local-feed/drills.md).

## 3. A batch was rejected

The loader stops at the first rejected batch (later batches may depend on it), prints it under `"rejected"` with the
reason, and exits 1. A rejection means bad data: the whole batch is rolled back, and its original payload and a one-line
reason are stored in `ingestion_quarantine`. Do not retry the same payload.

```sql
-- newest rejections, without the payload
SELECT quarantine_id, batch_id, rejection_reason, rejected_at
FROM ingestion_quarantine ORDER BY quarantine_id DESC LIMIT 20;

-- the original payload of one rejection, kept as received
SELECT payload FROM ingestion_quarantine WHERE quarantine_id = <id>;

-- the batch left no trace in the data
SELECT count(*) FROM ingestion_receipts WHERE batch_id = '<batch_id>';   -- expect 0
```

The payload may contain private source data: restrict who can read this table. Decide from the reason: fix the
source batch and publish it under a new `batch_id` (the same id with different content is rejected), or ask staff for
the corrected feed. Re-run the loader; accepted batches replay as no-ops.

Errors that are not bad data (database unreachable, missing table, lock timeout) are raised unchanged, are **not**
quarantined and do not count as a rejection. The loader ends with the original exception; fix the cause (start the
database, apply `sql/001_initial_schema.sql`) and re-run the same command, which is safe. Evidence: drills
[D4 (rejected whole), D5 (outage)](raw/2026-11-12-local-feed/drills.md); behaviour documented in
[INTERFACES.md](../docs/INTERFACES.md#3-data-layer-functions).

## 4. Reproduce the reference training run

Needs the full feed loaded (section 2) and `PROMISEOPS_DATABASE_URL` exported.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m promiseops.worker --mode train --train-end 2018-01-31T23:59:59-03:00 \
  --validation-end 2018-04-30T23:59:59-03:00 --as-of 2018-06-29T23:59:59-03:00 --skip-mlflow
```

Expected: exit code 0, last stdout line `{"mode": "train", "status": "completed", "model_version": "logistic_regression-...", "decision": "accept"}`;
about 7 s. The bundle is in `$PROMISEOPS_ARTIFACTS/candidate/` (`model.joblib`, `release.json`), the summary in `$PROMISEOPS_RELEASE`.

Check against the reference: train 43,238 orders, validation 20,230 (12.58% late), validation cohort hash `609f4a5e...`,
dataset 26 receipts `aca4817f...`, logistic regression recall@10% 0.2857, PR-AUC 0.2760, Brier 0.1089 versus baseline
0.1026 / 0.1258 / 0.1151, decision accept. The `model_version` suffix can differ between runs and machines (PostgreSQL
parallel sums, BLAS threads); cohorts, dataset identity and metrics must not. Details and cause:
[drills D7](raw/2026-11-12-local-feed/drills.md), [evidence.md](evidence.md) row "Reference training reproduced",
[reference-run-release.json](raw/2026-11-12-local-feed/reference-run-release.json).

Without `--skip-mlflow` the worker needs `MLFLOW_TRACKING_URI` and a 40-hex `CI_COMMIT_SHA`, and the tracking packages
(worker image only). Exit codes: [INTERFACES.md](../docs/INTERFACES.md#7-worker-srcpromiseopsworkerpy).

To check a bundle without loading the model: `python -c "from promiseops.bundle import verify_bundle; print(verify_bundle('<bundle_dir>')['model_version'])"`.

## 5. Inspect the cluster through CI

CI runs as `deploy-g01` and is the only way to see the cluster. Both jobs are manual and run on protected refs
(Pipelines, choose the job, Run).

- `inspect-own-namespaces`: deployments, replica sets, pods, services, HPAs, CronJobs and jobs with their images, recent
  events and Helm history in `g01-staging` and `g01-prod`, and pods and jobs in `g01-jobs`.
- `probe-platform`: lists platform names, endpoints and reachability without secret values. It is the source of the
  platform facts in the [README](../README.md#platform).

CI can manage configmaps, secrets, services, pods, deployments, replicasets, HPAs, cronjobs and jobs in staging and prod,
read jobs/pods/logs in `g01-jobs`, and only get/update/patch configmaps `team-dags` and `team-code` in `g01-platform`.
The gateway address and feed token are not available to CI; ask staff.

## 6. Publish DAGs and code to Airflow

On a `main` pipeline, `airflow-sync` runs by itself after `build-worker-image` has passed. It writes `team-dags` and
`team-code`. No click is needed.

1. `promiseops_training` (every 30 min) trains once per `training_code_sha256` in the build info, so docs-only merges
   do not retrain. A failed training run is not retried by itself. After fixing the cause, trigger the DAG with
   param `force` true. `promiseops_ingestion` runs daily.
2. Read the `airflow-sync-report.txt` artifact: key names, sizes and sha256 of each file in `team-dags` (DAGs, build
   info, `promiseops.zip`, `.airflowignore`) and `team-code` (`promiseops.zip`). Compare them with the commit and the
   worker image that the pipeline built.
3. The job replaces both configmaps (the staff keys `README` and `__init__.py` are kept), then re-reads them and prints
   `verified` per key. Whether this is the intended staff upload route is an open question in
   [INTERFACES.md](../docs/INTERFACES.md#9-open-questions).
4. End-to-end test: trigger `promiseops_e2e_test` in Airflow. It creates the tables if missing (`sql/*.sql` from the
   zip), ingests the feed (replay-safe), queues training, and tags the resulting MLflow run and model version
   `e2e=test`. Typical durations on the team platform: ingest about 2.5 min for 42 batches, training about 2 min
   after admission, sensor checks every minute.
5. If the sensor `wait_for_mlflow_run` times out (3 h) or fails, run CI job `inspect-own-namespaces` and read the
   training Job's state and logs in `g01-jobs` (exit codes: [INTERFACES.md](../docs/INTERFACES.md) §7). If the
   Job did finish, clear `wait_for_mlflow_run` and `label` in the same DAG run (Airflow: task, Clear, downstream on).
   This reuses the queued Job and does not train again.

## 7. Check the Airflow wiring

Evidence: [evidence index](evidence.md).

1. Open https://g01-airflow.mlops.qbootcamp.ir and trigger the DAG `promiseops_platform_check` (manual, no parameters).
2. Read the task logs: mount paths and `sys.path` (`locate`), module versions and whether `promiseops.data` imports
   (`modules`), the files in `/opt/airflow/team-code` (`locate`), which environment names are set (`env_names`; values
   are never printed), gateway `GET /feed` status (`gateway_feed`), database `SELECT 1` and `orders` count
   (`database`), MLflow `/health` status (`mlflow_health`), and the build info (`build_info`).
3. Expected: gateway status 200, and `orders` above 0 once the feed has been ingested into the team database
   (section 2). `skipped` or an exception class name points to a missing setting or a failing dependency.

## 8. Deploy and roll back

Every release goes through one `main` pipeline. A reviewed MR into `main` starts it; staging is automatic and
production waits for a person to press `deploy-prod`:

```
MR ──▶ main pipeline ──────────────────────────────▶ deploy-prod (manual) ──▶ prod-smoke
       build, test, Airflow sync, deploy staging,    promote the staging digest
       staging-smoke
```

Only protected refs get deploy credentials, and `main` is the only protected branch that deploys.

Nothing is referenced by tag. The image carries the reviewed bundle from `release/` at `/opt/promiseops/release`. The
worker image is built from that app digest, so the served bundle is also the incumbent that the next candidate must beat.

0. Promote a model (the human approval of the bundle): pick an MLflow model version whose gate decision is `accept`
   and that is not tagged `e2e=test`. Download `bundle/model.joblib` and `bundle/release.json` from its run, check that
   the SHA256 of `model.joblib` equals the run tag `model_sha256`, put both files in `release/` (nothing else) and open
   an MR to `main` that names the run id, version, metrics and SHA256. Never set an MLflow alias.
1. `main`: tests, lint, chart-lint, images, `airflow-sync`, and `deploy-dry-run` (`helm upgrade --install
   --dry-run=server` into `g01-staging`: checked by the real API server and admission, nothing created).
2. Staging: the same `main` pipeline runs `deploy-staging` by itself once `release/` holds a bundle
   (`helm upgrade --install --atomic --wait --timeout 5m`; Helm undoes a failed rollout; the release records the
   source commit). It waits for readiness (`/readyz`) and checks the running digest. Then `staging-smoke` runs the
   staff contract check `acceptance/live_api.py` as a Job inside `g01-staging` on that image, with the key and
   database from `runtime-config` (`ci/smoke.py`; CI never sees the key).
3. Production approval: press the manual job `deploy-prod` in that pipeline after `staging-smoke` has passed (the
   person who runs it is the approver, recorded in the `production` environment). It builds nothing. `deploy-prod`
   reads the digest and source commit
   that the staging release runs, checks that staging is ready on that digest and that this commit's tree is identical
   to the commit staging validated (`git diff --quiet`), and deploys exactly that digest to `g01-prod`. Then
   `prod-smoke` runs the same contract check inside prod. A pipeline whose commit differs from what staging validated
   (for example an older pipeline after a newer merge reached staging) is refused.
4. Rollback: in the latest pipeline play `rollback-prod` with `ROLLBACK_DIGEST=sha256:...` (the previous digest from
   the `production` environment history or `helm history`). Only a digest from this release's Helm history (Helm keeps 10
   revisions and `ci/deploy.py` prunes to 8 before each upgrade and rollback) is accepted. The job redeploys with `--atomic --wait`, checks readiness and the running digest, and
   records the source commit of the restored image in the release. Afterwards it runs the prod contract smoke on the
   restored digest. GitLab refuses deployment jobs from older pipelines, so to go forward again run a new pipeline, or
   play `rollback-prod` from the newest deploying pipeline with the newer digest. Drilled on production, including the
   roll forward; evidence: [raw/2026-11-15-prod/rollback.txt](raw/2026-11-15-prod/rollback.txt) and
   [raw/2026-11-16-final/drills.txt](raw/2026-11-16-final/drills.txt).

   Caveat: an image older than the data-clock change (section 9) does not know `--as-of data`. A rollback to such an
   image renders the current chart with the CronJob command `promiseops score --as-of data`, so the CronJob fails if
   prod stays rolled back over 03:00. Roll forward, or redeploy the matching commit.
5. Load and scoring evidence: in the deploying `main` pipeline play `load-test-prod` (variables `LOAD_RPS`, `LOAD_SECONDS`,
   `LOAD_WATCH_AFTER`; prints the HPA every 15 s) and `score-prod` (`SCORE_AS_OF`, `SCORE_WINDOW_HOURS`). Both run as
   Jobs inside prod on the deployed digest (`ci/incluster.py`). Record pipeline, job IDs and digest in
   [evidence.md](evidence.md).

Incident and failure drills: play `drill-prod` in the deploying pipeline with the variable `DRILL`. Each drill prints
the ready replicas every 5 s and exits 0 only when its claim held.

| `DRILL` | What it does and checks |
|---|---|
| `delete-one-pod` | Deletes one API pod; readiness recovers (section 11.2) |
| `delete-all-pods` | Deletes every API pod; readiness drops to 0, the alert fires, then the Deployment replaces the pods and it clears |
| `failed-rollout` | Upgrades with `PROMISEOPS_RELEASE_DIR=/nonexistent`; Helm `--atomic` rolls back by itself, and the history, digest and ready replicas are checked (section 11.1) |
| `mlflow-down` | Upgrades with an unreachable `MLFLOW_TRACKING_URI`; the contract smoke Job must pass, then the revision is restored (section 11.3) |
| `version-replay` | Posts `/predict` with `REPLAY_REQUEST_ID` and `REPLAY_ORDER_ID` from a Job and writes `replay.json`. Run it before and after a version change, and pass the first `replay.json` as `REPLAY_EXPECT` (a File variable, a repo path, or the JSON body itself) to prove the same request id returns the same body. With `REPLAY_EXPECT` set and `REPLAY_REQUEST_ID` empty (the CI default), the request id is taken from the expected body; with neither, it is `drill-replay-1` |
| `run-cronjob` | Creates a Job from `cronjob/promiseops-scoring`; the result is in `score-result.json` (section 9) |

Evidence: [raw/2026-11-16-final/drills.txt](raw/2026-11-16-final/drills.txt).

Every pod and Job that CI creates sets `automountServiceAccountToken: false`, because the staff admission policy
`promiseops-pods` rejects projected service-account tokens. A Job that creates no pod and reports `FailedCreate ...
Manually projected API tokens are forbidden` in `kubectl get events` is missing that setting.

The public hosts (`https://g01-staging.mlops.qbootcamp.ir`, `https://g01-prod.mlops.qbootcamp.ir`) reach the API through
the staff Traefik ingress: backend Service `promiseops` port 8080 (created by the chart), and only pods labelled
`promiseops.io/http: "true"` are reachable through the staff NetworkPolicy. Symptoms: Traefik `404 page not found` means
the backend Service or port is missing; `503` means the Service has no ready endpoints; an instant `502` means the pods
are not reachable (the label is missing). `/healthz` and `/readyz` are open; `/predict` and `/metrics` need `X-API-Key`. The smoke and load jobs still run inside the namespace with the key from
`runtime-config`.

Helm keeps each revision as a Secret and the namespaces allow 20 Secrets (two are staff's). `ci/deploy.py` keeps 10
revisions (`--history-max 10`) and deletes the oldest release Secrets before every upgrade and rollback, so a rollback
target must be among the last 8 revisions. A deploy failing with `exceeded quota ... count/secrets` means the prune did
not run.

## 9. Run batch scoring

Drilled on production with `score-prod`; evidence: [raw/2026-11-15-prod/score-2018-06-29.txt](raw/2026-11-15-prod/score-2018-06-29.txt).

- Daily: in prod the CronJob `promiseops-scoring` runs `promiseops score --as-of data --window-hours 336` at 03:00 by the
  cluster clock (UTC; the CronJob sets no time zone).
  `--as-of data` takes the company clock from the feed: the newest orders batch released (`max(available_at)` of the
  orders receipts). It scores the orders released in the 336 h (14 days) before that moment (`approved_at` in
  `(as_of - 336 h, as_of]`). Staging has no CronJob. The result is one JSON line in the pod log
  (`kubectl -n g01-prod logs job/<job>`); stderr carries structured logs. `PROMISEOPS_AS_OF` is unset, so the API
  keeps the wall clock. Drilled with `drill-prod` and `DRILL=run-cronjob`; evidence:
  [raw/2026-11-16-final/drills.txt](raw/2026-11-16-final/drills.txt).
- Manual run: `kubectl -n g01-prod create job --from=cronjob/promiseops-scoring score-manual`, then read its log.
  Delete the job afterwards (`kubectl -n g01-prod delete job score-manual`).
- Run for a chosen moment from CI: play `score-prod` with `SCORE_AS_OF` (ISO 8601 with offset) and
  `SCORE_WINDOW_HOURS`. The result is in the artifact `score-result.json`.
- Replay for a past moment: `promiseops score --as-of 2017-04-10T03:00:00+00:00` (optionally `--window-hours`). The
  same model and `as_of` reproduce the same output and insert no new `predictions` rows.
- Exit codes: 2 bad arguments or missing `PROMISEOPS_DATABASE_URL`; 3 no valid bundle (check the bundle log reason);
  1 scoring failed (the log names the error class only).

## 10. Monitoring and retraining

The DAG `promiseops_monitoring` (daily, one run at a time) posts `mode=monitor-train` to the gateway with request id
`monitor-<hash of the DagRun id>`. The worker compares the incumbent bundle with the data and persists a report. It
fits a candidate only if retraining is recommended. It never promotes or deploys: candidate gates and human approval
(section 8) still apply. Monitoring reads the latest stored prediction per order, so run scoring first (section 9).
Exercised on production data; evidence: [evidence index](evidence.md).

Reading the result:

1. In MLflow, experiment `promiseops-late-delivery`, filter `tags.mode = "monitor"`. The run has tags
   `retrain_recommended`, `retrain_status` (`not_recommended`, `pending`, `retrained`, `insufficient_cohort`,
   `failed`), `reasons` (exact triggers with counts, separated by ` | `) and `training_run_id` when a fit ran; metrics
   `drift.<previous|latest>.<feature>` and `labels.*`; and the artifact `report.json` with everything, including `notes`.
2. `notes` explain what was not evaluated: a drift window under 100 unique orders, or fewer than 100 unique mature
   orders or a single class. Automatic retraining is suppressed in these cases; this is not an error. Very few late
   orders still count as sufficient: at the default `as_of` 2018-06-29, 3 of 3,017 mature orders are late, average
   precision is 0.0041 and a retrain is recommended, while the top 10% holds 2 of the 3 late orders. Read `labels.late`
   and `labels.recall_at_10` before trusting an average-precision reason.
3. Drift is reviewed at 0.2 (PSI numeric, TVD categorical) and counts as persistent only if it holds in both
   consecutive seven-day windows. A drift-only report with insufficient labels recommends nothing; look at the
   features by hand.
4. A recommendation is an operational trigger, not proof that a new model is better. Read the `training_run_id` run
   and its gate decision, and promote through the normal approval path only if it was accepted.

Idempotence: a scheduled run first looks in MLflow for a monitor run of the same incumbent model and the same `as_of`.
The incumbent is `incumbent_model_version` in `promiseops_build.json`, which `airflow-sync` takes from
`release/release.json`; the run tag it matches is `model_version`. If such a run finished, or is still running and
younger than the sensor timeout (3 h), the run skips submit, wait and summarize, and the first task logs which run
already covers it. A failed or killed run, or one left running longer than that (a worker that died without closing
it), does not count, so the next daily run monitors again. A new build with the same incumbent (a docs-only merge)
therefore does not monitor and retrain the same model again; build files published before this rule fall back to the
build's source commit. Only `as_of` is compared: set `force=true` in the trigger conf to monitor again anyway, for
example after a change to the monitoring code or with other `train_end`/`validation_end`. The commit-keyed rule was
drilled with two runs on the same `as_of` ([raw/2026-11-16-final/airflow-drills.txt](raw/2026-11-16-final/airflow-drills.txt));
the model-keyed rule with run `verify_model_key_20261120` ([evidence index](evidence.md)).

Gateway errors: `submit` retries twice. If the gateway still answers 5xx (as on 2026-11-20, HTTP 500 to
`POST /training` while `GET /feed` worked), the DagRun fails and nothing is queued; the next daily run tries again.
If it repeats, escalate to staff with the DagRun id and the time (section 11.6).

Trigger it: in Airflow, trigger `promiseops_monitoring`, optionally with conf `{"train_end": ..., "validation_end": ...,
"as_of": ...}` (defaults are the 2018 reference cutoffs). The last task prints `retrain_recommended`, the reasons and
the training run id. The sensor waits up to 3 hours for the worker's monitor run; if it times out, check the Job in
your jobs namespace. Local run: `python -m promiseops.worker --mode monitor-train --train-end ... --validation-end ...
--as-of ... --skip-mlflow`, then read `$PROMISEOPS_ARTIFACTS/report.json`.

## 11. Incidents, recovery and escalation

Drilled on production: failed rollout (11.1), pod deletion (11.2), MLflow outage (11.3), metrics and alerts (11.7) and
the weaker-candidate gate path (11.5). Not yet drilled: bad feed batch on the platform (11.4) and secrets and
escalation (11.6).

### 11.1 Readiness incident

The rollout half is drilled on production with `drill-prod` and `DRILL=failed-rollout`: a release that cannot become
ready is rolled back by Helm `--atomic` while both replicas stay ready; evidence:
[raw/2026-11-16-final/drills.txt](raw/2026-11-16-final/drills.txt).

Symptoms: `/readyz` returns 503, `promiseops_ready` is 0 and the readiness alert fires in Grafana.

1. Read the API pod logs and find the fixed reason: `bundle_invalid` or `readiness_db_failed`. If CI cannot read them, ask staff.
2. `bundle_invalid` means the bundle in the running image is bad. Roll back by digest: play `rollback-prod` with the last good `ROLLBACK_DIGEST` (section 8, step 4).
3. `readiness_db_failed` means the database is down or unreachable. Do not roll back. Wait, and escalate to staff if it stays down. The API keeps serving stored replays meanwhile.
4. Verify: `GET /readyz` returns 200, `promiseops_ready` is 1 and the alert clears.

### 11.2 Pod deletion

Drilled on production with `drill-prod`; evidence: [raw/2026-11-15-prod/pod-delete-and-alerts.txt](raw/2026-11-15-prod/pod-delete-and-alerts.txt).
Deleting one pod leaves 1 of 2 replicas ready for about 30 s. The readiness alert fires and clears.

1. Deleting a pod is safe. The Deployment creates a replacement.
2. The rollout uses `maxUnavailable: 0`, a 10 s `preStop` delay and two replicas, so no request should fail.
3. Run `inspect-own-namespaces` and check that the replacement pod is Running and Ready and the pod count is back to the desired number.
4. To show it, run `acceptance/live_api.py` against the URL during the delete. Expect no failed requests.

To repeat the drill, play `drill-prod` with `DRILL=delete-one-pod` (or `delete-all-pods`).

### 11.3 MLflow outage

Drilled on production with `drill-prod` and `DRILL=mlflow-down`: with an unreachable MLflow the API stays ready, serves
and answers repeated `request_id`s with the stored body; evidence:
[raw/2026-11-16-final/drills.txt](raw/2026-11-16-final/drills.txt).

1. Serving is not affected. The API never reads MLflow.
2. The training DAG sensor (`wait_for_mlflow_run`) waits and retries. The training Job may already be running in `g01-jobs`.
3. Check MLflow `/health` with the platform check DAG (task `mlflow_health`).
4. After recovery, rerun `promiseops_training` with `force=true`. If the Job already finished, clear the waiting task instead (section 6, step 5), so nothing trains twice.

### 11.4 Bad feed batch

Not yet drilled on the platform. The local ingestion drills are in section 3.

1. The batch is rejected and stored in `ingestion_quarantine` (section 3). The ingestion task fails without retry.
2. Read the newest rejection reason with the SQL in section 3. Do not retry the same payload.
3. Fix it upstream: ask staff for a corrected feed, or publish the fix under a new `batch_id`. The same id with different content is rejected.
4. Rerun `promiseops_ingestion`. Batches already accepted replay as no-ops.
5. Check that the rejection is in `ingestion_quarantine` and the receipt counts match the feed.

### 11.5 Weaker candidate

The gate path ran on production data: a monitoring-triggered candidate equal to the incumbent was accepted (the gates
allow equal) and registered without promotion; evidence: [evidence index](evidence.md). A strictly weaker candidate is
rejected by the same comparison (covered by tests).

1. The gate compares the candidate with the incumbent. A weaker candidate gets the decision `reject`.
2. No model version is registered, so nothing is promoted and the release does not change.
3. Read the gate decision and the metrics in the MLflow run.
4. Do nothing in production. The current release stays as it is.
5. Keep the run for the record. A better candidate needs a new training run.

### 11.6 Secrets and escalation

Not yet drilled.

1. Secrets come from staff: `runtime-config` (API key), `registry-pull` (image pull) and the Airflow environment. Ask staff for changes.
2. Never print or commit secrets. `.env` is gitignored. Check names with `env_names`, never values.
3. If a secret may have leaked, tell staff at once.
4. Escalate platform faults (cluster, Airflow, MLflow, gateway) to the course staff channel. Include the pipeline and job IDs and the fixed reason, if the API logged one.

### 11.7 Metrics and alerts

Drilled on production. The p95 latency alert fires under a 50 rps overload and clears afterwards, and the readiness
alert fires and clears with a pod deletion; evidence: [raw/2026-11-15-prod/pod-delete-and-alerts.txt](raw/2026-11-15-prod/pod-delete-and-alerts.txt) and
[raw/2026-11-15-prod/load-50rps-overload-and-alert.txt](raw/2026-11-15-prod/load-50rps-overload-and-alert.txt).
The dashboard and alert rules are in `deploy/grafana/`.

1. Grafana dashboard "PromiseOps API" shows request rate, latency p95, errors, readiness and model version.
2. Prometheus scrapes the headless `promiseops-metrics` Service.
3. During an incident the readiness alert fires. After recovery it clears.
4. Record the dashboard and the alert times in the evidence.
