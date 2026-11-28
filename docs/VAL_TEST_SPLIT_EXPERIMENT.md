# Validation/test split, recency and tuning experiments

Owner: Fariba Azhdarpour. Status: supplementary evaluation, **no change to the pipeline, the cohort rules or the
served model** (`logistic_regression-947c2e936b14`, v4).

Scripts: `experiments/val_test_split_experiment.py`, `experiments/recency_and_tuning_experiment.py`
(read-only: SELECT on PostgreSQL, nothing registered in MLflow). Outputs: `artifacts/val_test_experiment/*.csv`.

## 1. Question

The reference split is chronological (train to Jan 2018, validation Feb-Apr, test May-Jun 2018). Review feedback:
validation and test look different, so keep train chronological but build validation and test from the **orders**
of the later period and re-check. We also looked at hyper-parameter search and at training on more recent data.

## 2. Method

- Same code paths, cutoffs and models as the team (`train_end` 2018-01-31T23:59:59-03:00, 30-day maturity window,
  baseline + LogisticRegression + HistGradientBoosting). Cutoffs use the fixed `-03:00` offset exactly like the worker
  (a local-zone version differed by one hour during Brazilian summer time and changed 4 of 43,238 train orders).
- Reproduction check: train 43,238 (5.40% late), validation 20,230 (12.58%), test 13,028 (3.98%), LR test recall@10%
  0.335 / precision@10% 0.134 / PR-AUC 0.112 / Brier 0.0369 = the model card.
- Splits compared on the same fitted models. The pool is every order approved 2018-02-01..2018-06-30 whose label is
  available by 2018-08-29 (33,268 orders, 9.2% late):
  - **A** chronological (reference).
  - **B** whole calendar weeks alternate validation/test (deterministic).
  - **C** each order assigned by `sha256(order_id) % 100` (order level).
- 95% intervals: bootstrap over orders (300 resamples). They ignore weekly correlation, so B and C are slightly narrow.

## 3. Findings

### 3.1 The reference validation and test are not alike

Monthly late rate of the pool: Feb 13.6%, Mar 19.2%, Apr 4.6%, May 6.5%, Jun 1.1%.

| Split | Validation (n, late) | Test (n, late) | Adversarial AUC val vs test |
|---|---|---|---|
| A chronological | 20,230, 12.58% | 13,028, 3.98% (519 late) | 0.768 |
| B week blocks | 17,398, 9.39% | 15,870, 9.08% (~1,441 late) | 0.590 |
| C order level | 16,741, 9.42% | 16,527, 9.06% | 0.501 |

Train vs later periods (adversarial AUC): validation A 0.817, test A 0.926. Largest feature shifts (train vs test A):
`total_freight` PSI 0.32, `promise_days` PSI 0.16, `primary_category` TVD 0.19.

### 3.2 Ranking quality is stable, prevalence-dependent metrics are not

LogisticRegression, recall@10% (lift@10% = precision@10% / late rate):

| Split | Validation recall@10% | Test recall@10% | Test PR-AUC | Test Brier |
|---|---|---|---|---|
| A | 0.286 | 0.335 (0.296-0.379) | 0.112 | 0.0369 |
| B | 0.307 | 0.315 (0.297-0.333) | 0.221 | 0.0796 |
| C | 0.303 | 0.319 (0.298-0.340) | 0.225 | 0.0792 |

Following the top 10% finds about three times the late orders of a random 10% in every split. PR-AUC and Brier move
with the late rate and must not be compared across cohorts; report lift@10% next to them. Test B has about 2.8 times
more late orders than test A, so its intervals are narrower.

### 3.3 Model choice does not depend on the split

LogisticRegression beats HistGradientBoosting in A, B and C (validation PR-AUC 0.276/0.243, 0.225/0.191, 0.222/0.191).
Order-level (C) and week-block (B) results are almost identical, so same-week leakage is small for this model; B is
kept as the conservative choice.

### 3.4 Calibration

Calibrators fitted on validation and judged on test (Brier, raw -> isotonic): A 0.0369 -> 0.0441 (worse),
B 0.0796 -> 0.0769, C 0.0792 -> 0.0768 (better). A calibrator fitted on one regime hurts when the late rate changes,
which is consistent with the earlier temporal-slice diagnostic (calibrated on March-like data, judged on April). Ranking is unchanged by calibration.
A fixed calibrator in production is therefore not recommended; a periodic refit on recent mature labels would fit
the existing monitoring/retraining loop.

### 3.5 Training on more recent data (D)

Both models trained on the old window (A) and on a later window (D) are scored on the same week-block validation/test
orders after D's `train_end` (30-day maturity applied).

| D train_end | Eval pool (val/test n) | LR test recall@10%, A vs D | LR test PR-AUC, A vs D | Mean pred (D) vs observed |
|---|---|---|---|---|
| 2018-03-31 | 10,369 / 9,283 | 0.381 vs 0.354 | 0.107 vs 0.100 | 5.4% vs 3.7% |
| 2018-04-30 | 7,161 / 5,867 | 0.323 vs 0.384 | 0.098 vs 0.115 | 6.8% vs 3.4% |

Training to March gives no gain (possibly because Feb-Mar late labels are still partly missing at that cutoff; not tested). Training to April gives
higher point estimates in recall and PR-AUC (HGB test recall 0.273 -> 0.359) but the intervals overlap (about 200 late
orders per test half), Brier is not better, and probabilities are over-estimated because the training late rate
rises to 7.5%. Not conclusive; no promotion is proposed on this evidence.

### 3.6 Hyper-parameter search (T)

Random search on validation B only (LR: 12 values of `C`; HGB: 25 draws), default model as trial 0, test scored once.

| Model | Test recall@10% | Test PR-AUC | Test Brier | Gates vs default |
|---|---|---|---|---|
| LR default | 0.315 | 0.221 | 0.0796 | - |
| LR tuned (`C` = 70.7) | 0.314 | 0.220 | 0.0796 | **recall fails** (0.001 lower), rejected |
| HGB default | 0.267 | 0.192 | 0.0805 | - |
| HGB tuned (8 leaves, 134 iterations, lr 0.038, min leaf 246, l2 2.3) | 0.297 | 0.213 | 0.0800 | pass |

`C` is irrelevant for LR (validation PR-AUC 0.2257-0.2260 across the range). HGB improves with much stronger
regularisation but stays below LR. The contract's zero-tolerance recall gate rejects a candidate that is only noise-level
different, as designed.

## 4. Decision

1. Keep v4 in production; no change to `cohorts.py`, the worker arguments, the gates or the deployment.
2. Keep the chronological split as the reference (it matches the replay/monitoring setting) and report the week-block
   split B as a supplementary, same-distribution evaluation. The old test period is now historical: its orders are part
   of the B pool, so it is no longer an untouched test for new selection decisions.
3. Report lift@10% beside PR-AUC/Brier whenever cohorts with different late rates are shown.
4. Follow-ups, not done: periodic retraining with a later `train_end` plus a refreshed calibrator, evaluated with a
   paired bootstrap on identical orders; seller/route history features built only from labels mature at prediction time.

## 5. Limitations

- Splits B and C share weeks between validation and test; they measure quality under a similar regime, not forward
  generalisation. Split A measures the latter.
- Labels for B/C/D pools use `as_of` 2018-08-29 (A validation uses 2018-06-29).
- Intervals ignore weekly correlation; D pools after April are small.
- Results come from one dataset snapshot (`olist-course-data` v2026.11.06).

## 6. Reproduce

```bash
set -a; . ./.env; set +a
python experiments/val_test_split_experiment.py        # splits, shift, calibration
python experiments/recency_and_tuning_experiment.py    # recency and tuning (~1-2 min)
```
