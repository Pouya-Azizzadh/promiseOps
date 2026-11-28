# Model data decisions

Owner: Fariba Azhdarpour (data checks, preprocessing and modeling).
Status: draft for team review.

This document records what the data looks like **from the model's point of view**,
which problems matter for training and evaluation, and what we decided to do about
each one. Ingestion-level quality checks are in `docs/DATA_QUALITY.md`; this document
starts where that report ends.

## 1. Data snapshot

| Item | Value |
|---|---|
| Feed package | `olist-course-data` v2026.11.06, `student-company-feed.zip` |
| Feed archive SHA256 | `698c6d307c2d6b6b9ff210a6d6842042879a191067d7f3b0d5772702bcba9ffb` |
| Batches ingested | 42 (0 quarantined) |
| Orders / outcomes | 96,393 / 96,393 |
| Feature source | `promiseops.data.build_features` (15 contract features + `late_label`) |
| Overall late rate | 6.78% (6,531 late orders) |

Reproduce: load the feed with `scripts/load_feed.py`, then run
`notebooks/01_eda.ipynb`. All dates below are `America/Sao_Paulo` local time.

## 2. Cohorts

| Cohort | Orders approved | Labels used | Late rate (all labels) |
|---|---|---|---|
| Train | 2017-01-01 to `train_end` − 30 days (2018-01-01) | available on/before `train_end` | 5.40% (43,238 orders) |
| Gap (unused) | 2018-01-02 to 2018-01-31 | — | — |
| Validation | 2018-02-01 to 2018-04-30 | available on/before `as_of` ≥ 2018-06-29 | 12.58% (20,230 labelled orders) |
| Test (untouched) | 2018-05-01 to 2018-06-30 | available on/before `as_of` ≥ 2018-08-29 | 4.03% |
| Replay / monitoring | 2018-07-01 to 2018-08-31 | released over time | 4.79% |

Worker arguments for the reference run:
`--train-end 2018-01-31T23:59:59-03:00 --validation-end 2018-04-30T23:59:59-03:00 --as-of 2018-06-29T23:59:59-03:00`.

## 3. Findings and decisions

| # | Issue | Evidence | Impact | Decision | Where implemented |
|---|---|---|---|---|---|
| 1 | Strong class imbalance | Late rate 6.78% overall, 3–4% in most 2017 months | Accuracy is meaningless; a constant model scores ~93% | Use contract metrics only (recall@10%, precision@10%, PR-AUC, Brier); always report the cohort's base rate next to PR-AUC | evaluation code |
| 2 | Prevalence shift over time | Monthly late rate: 12.2% Nov 2017, 13.6% Feb 2018, 19.2% Mar 2018, 1.2% Jun 2018. Trained models predict a mean risk of ~5.5% on validation where the true rate is 12.6% | Metrics are not comparable across cohorts; max recall@10% in validation is ~79%; probabilities are under-calibrated in high-lateness periods (ranking is still useful) | Keep the chronological split; compare candidate and champion only on identical IDs; document base rate per cohort | evaluation report |
| 3 | Label censoring near `train_end` | Jan 2018: 37.5% labelled by 2018-01-31 and late rate among them 0.0% vs 5.7% true. Days from approval to label: on-time p50 16 / p95 29.5; late p50 38 / p95 65.6 / p99 106.5 | Recent training orders would be almost all "on time"; model learns too low a risk | Maturity window H = 30 days: train only on orders approved on/before `train_end` − 30 days. Initially proposed H = 60 (99.93% labelled, 5.34% seen vs 5.41% true); revised to 30 after the ablation in Section 4. H is a parameter (`MATURITY_DAYS`) | `train_candidate` |
| 4 | Same censoring in evaluation | Same mechanism as #3 | Validation metrics biased toward "on time" | Evaluation `as_of` ≥ `validation_end` + 60 days (contract allows `validation_end <= as_of`) | worker / DAG arguments |
| 5 | 2016 launch period is atypical | 266 orders, no orders in Nov 2016, late rate 0.8%, 17% have `promise_days` > 60 (vs < 1% later) | Noise from a different regime | Exclude orders approved before `train_start` = 2017-01-01 (≈0.7% of train) | `train_candidate` |
| 6 | Heavy right skew and outliers | `total_price` median 86.6 / p99 990 / max 13,440; `total_weight_g` max 184,400; similar for `payment_total`, `total_freight` | Destabilises linear models; no effect on trees | Do not drop rows (they must be scored in production). LogisticRegression: `log1p` on the 4 money/weight features + `StandardScaler`. HGB: no transform | Pipeline |
| 7 | Non-linear `promise_days` | Late rate 10.0% (≤10 d), 4.5% (10–15 d), ~7.8% (15–25 d), 2.2% (> 40 d) | A single linear term misses the shape | LogisticRegression: `SplineTransformer` on `promise_days`. HGB: raw value | Pipeline |
| 8 | Rare categories | Seller state 8/22 values < 50 rows; category 15/74 values < 50 rows; RR customer state 41 rows | Overfitting on rare one-hot columns | `OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist")`, fitted on train only | Pipeline |
| 9 | Unseen categories at serving | New categories/states can appear after training | Errors or arbitrary predictions | LR: `handle_unknown="infrequent_if_exist"`; HGB: `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)` | Pipeline |
| 10 | Unknown product category | 1.41% of orders (`primary_category == "unknown"`) | Enough rows to learn from | Keep `unknown` as a regular category | Pipeline (no special handling) |
| 11 | Zero product weight | 6 products, 22 orders (0.02%) | Order weight understated for 22 orders | Keep and document; no indicator column | none |
| 12 | `max_installments == 0` | 2 orders, both credit card | Likely data entry error; negligible | Keep and document | none |
| 13 | Missing values | None in the 15 features | — | Keep a `SimpleImputer` in the Pipeline as a serving safeguard | Pipeline |
| 14 | Covariate drift | Replay vs train medians: `promise_days` 24 → 17, `total_weight_g` 810 → 600; debit card share 1.0% → 4.0% | Expected PSI/TVD alerts during replay | Monitor with the contract PSI/TVD rules; use as a demo case | monitoring |
| 15 | Large cohorts in `build_features` | The order-ID list is bound once per query (measured: 65,533 IDs work, 65,534 fail); PostgreSQL allows 65,535 parameters | Calls with ~96k IDs failed | `build_features` now chunks internally (20,000 per query, `refactor/data`); `load_cohort` keeps 5,000-ID batches | `promiseops.data.features`, `load_cohort` |

## 4. Evidence: maturity window ablation

LogisticRegression (the selected approach in every run), scored on validation.
Fold A uses the contract's reference cutoffs; fold B is our split. Neither touches the test period.

| Fold | H (days) | Train orders | Train late rate | recall@10% | PR-AUC | Brier |
|---|---|---|---|---|---|---|
| A: train to 2017-10-31, val Nov–Dec 2017 | 0 | 27,972 | 3.27% | 0.167 | 0.145 | 0.0948 |
| | **30** | 26,122 | 3.49% | 0.167 | 0.144 | **0.0945** |
| | 60 | 22,052 | 3.47% | 0.161 | 0.138 | 0.0946 |
| B: train to 2018-01-31, val Feb–Apr 2018 | 0 | 45,807 | 5.09% | 0.284 | 0.280 | 0.1093 |
| | **30** | 43,238 | 5.40% | 0.286 | 0.276 | **0.1089** |
| | 60 | 38,245 | 5.38% | 0.272 | 0.265 | 0.1093 |

- H = 60 is the worst setting in both folds: it drops 16–21% of the most recent orders.
- H = 30 already restores the training late rate (same as H = 60), ranks within 0.004 of H = 0
  (recall@10% equal or better, PR-AUC slightly lower) and has the best Brier score in both folds.
- H = 0 ranks well but learns a biased (too low) late rate from censored labels.
- Decision: H = 30 days for training. Evaluation keeps `as_of` ≥ `validation_end` + 60 days,
  where only label completeness matters.

Source: `notebooks/02_model_training.ipynb` (model training merge request).

## 5. Preprocessing summary

| Column group | LogisticRegression | HistGradientBoosting |
|---|---|---|
| `total_price`, `payment_total`, `total_freight`, `total_weight_g` | impute → `log1p` → scale | impute |
| `promise_days` | impute → spline | impute |
| other numeric | impute → scale | impute |
| 4 categorical | `OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist")` | `OrdinalEncoder(unknown_value=-1)` + native categorical support |

All preprocessing lives inside one scikit-learn `Pipeline`, so training and serving
use exactly the same transformations and nothing is fitted on validation or test data.

## 6. Open items

- Confirm cohort dates and H = 30 days with the team.
- After training: permutation importance (expected strong features: `customer_state`, `promise_days`).
- (Resolved) The feed loader is `scripts/load_feed.py`; ID chunking lives in `build_features` (decision #15).
