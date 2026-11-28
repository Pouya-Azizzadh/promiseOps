# Local feed load and drills, 2026-11-12

Environment: `main` @ `6aed381`, Python 3.12.16 from `requirements.lock`, PostgreSQL 16.15 (Docker, `127.0.0.1:55432`), fresh database `promiseops_feed` with `sql/001_initial_schema.sql`.
Feed: `student-company-feed` from the GitLab Package Registry, 42 releases, `manifest.json` `included_orders` 96,393. All 42 `file_sha256` and `payload_sha256` values verified before loading.
Connection settings come from `.env` (`set -a; . ./.env; set +a`); no credentials appear below.

## D0: full load
```
python scripts/load_feed.py data/student-company-feed
→ batches 42, new 42, replayed 0, rejected [], 17.6 s   (load-full.json)
```
| Table | Rows | Manifest |
|---|---|---|
| orders | 96,393 | 96,393 included |
| outcomes | 96,393 | 96,393 |
| items / payments | 110,101 / 100,668 | – |
| customers / sellers / products | 96,393 / 2,970 / 32,199 | – |
| ingestion_receipts / quarantine | 42 / 0 | 42 releases |

Integrity: 0 orders without items, 0 without payments, 0 outcomes before approval; late rate 6.78% (matches docs/MODEL_DATA_DECISIONS.md §1).

## D1: full replay is a no-op
```
python scripts/load_feed.py data/student-company-feed
→ batches 42, new 0, replayed 42, rejected [], 3.4 s; orders still 96,393; quarantine still 0
```

## D2: team-controlled incremental replay (fresh database `promiseops_replay`)
```
--as-of 2018-03-01T00:00:00+00:00 → 10 new;            orders 56,245, receipts 10, last available_at 2018-02-26
--as-of 2018-06-01T00:00:00+00:00 → 12 new, 10 replayed; orders 76,211, receipts 22, last available_at 2018-05-21
```

## D3: tampered file is refused before ingestion
One byte added to `orders-20180813.json` in a copy of the feed:
```
ValueError: file_sha256 mismatch: orders-20180813.json
```

## D4: bad data with a valid checksum is rejected whole and quarantined
`orders-20180813` with the last item's `product_id` pointing to a missing product, checksum recomputed:
```
rejected: IntegrityError (ForeignKeyViolation, constraint items_product_id_fkey, sqlstate 23503)
rows changed: orders 0, items 0, payments 0, ingestion_receipts 0, ingestion_quarantine +1
quarantine row: orders-20180813 | same reason | payload kept: True
```

## D5: outage is not a rejection
Database unreachable:
```
sqlalchemy.exc.OperationalError: (psycopg.OperationalError) connection failed … Connection refused
```
Raised unchanged; nothing quarantined.

## D6: features on the full dataset
```
build_features(all 96,393 ids, as_of 2018-12-01) → 96,393 rows in one call (internal chunking), 3.8 s
columns == contracts/features.json: True; nulls: 0
max |features − independent SQL|: item_count 0, total_price 2.3e-13, payment_total 1.1e-13   (no join inflation)
labeled=True: 96,393 rows, late rate 6.78%
```

## D7: reference training run reproduced
```
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m promiseops.worker --mode train --train-end 2018-01-31T23:59:59-03:00 \
  --validation-end 2018-04-30T23:59:59-03:00 --as-of 2018-06-29T23:59:59-03:00 --skip-mlflow
→ logistic_regression-ed82c881a975, accept vs baseline, 7.2 s   (reference-run-release.json)
```
| | This run | Evidence row "Baseline + two approaches" (Fariba, local) |
|---|---|---|
| train n / late | 43,238 / 2,333 (5.40%) | 43,238 orders, 5.40% |
| validation n / prevalence / cohort | 20,230 / 12.58% / `609f4a5e…` | 20,230 / 12.58% / `609f4a5e…` |
| dataset | 26 receipts, `aca4817f…` | 26 receipts, `aca4817f…` |
| LR recall@10% / PR-AUC / Brier | 0.2857 / 0.2760 / 0.1089 | 0.286 / 0.276 / 0.1089 |
| baseline recall@10% / PR-AUC / Brier | 0.1026 / 0.1258 / 0.1151 | 0.103 / 0.126 / 0.1151 |
| HGB recall@10% / PR-AUC / Brier | 0.2417 / 0.2432 / 0.1098 | – |
| model_version | `logistic_regression-ed82c881a975` | `logistic_regression-c8952881a0ae` |

Cohorts, dataset identity and every metric reproduce; the model bytes do not. Cause, measured:
1. **PostgreSQL parallel aggregation.** With `max_parallel_workers_per_gather = 2`, `SUM(double precision)` adds rows in a different order per run. The training cohort frame differed between two runs of the *same* code in 7 `total_price` and 15 `total_freight` values, by one ulp (e.g. `58.96` vs `58.959999999999994`). Old (`ad1e2fe`) and refactored code are both affected.
2. **Multithreaded BLAS.** Without `OMP_NUM_THREADS=1`, two runs on identical input gave predictions differing by ≤ 3e-13 and different bytes. With it (the app/worker image sets it in `Dockerfile`), two runs were byte-identical.

Impact: metrics and gate decisions are stable; only `model_sha256`/`model_version` change between rebuilds. The released bundle must therefore be the exact artifact produced by the queued worker and logged to MLflow, never a rebuild. Proposed fix (not in this change): sum money as `numeric` in the feature SQL (`SUM(i.price::numeric)::float`), which is exact and order-independent.
