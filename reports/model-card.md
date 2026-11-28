# Model card — PromiseOps late-delivery risk

Owner: Fariba Azhdarpour (data checks, preprocessing, modeling). Reviewer: _pending (MR !5)_.
Evidence: `notebooks/01_eda.ipynb`, `notebooks/02_model_training.ipynb`,
`docs/MODEL_DATA_DECISIONS.md`.

## Business scope

Rank newly approved orders by the risk that they will be delivered after the date promised
to the customer, so that operations can review the riskiest 10% first. The score is a
prioritisation signal, not a guarantee and not an exact probability (see Calibration).
Cancellation risk is out of scope.

## Prediction time and target

- Prediction time: when the order is approved (`orders.approved_at`).
- Target: `late = local_date(delivered_at, America/Sao_Paulo) > promised_date`.
- Label knowledge time: `outcomes.available_at` (includes the feed's 7-day reporting delay).

## Features

The 15 contract features from `promiseops.data.build_features`, shared by training and serving:

| Group | Features |
|---|---|
| Items | `item_count`, `seller_count`, `total_price`, `total_freight`, `total_weight_g`, `interstate_fraction` |
| Payments | `payment_total`, `max_installments`, `primary_payment_type` |
| Order | `promise_days`, `approval_hour`, `approval_weekday` |
| Geography / product | `customer_state`, `primary_seller_state`, `primary_category` |

Items and payments are aggregated separately before joining, so amounts and counts are not
multiplied. No delivery outcome, review, final status or order ID is a feature.

## Cohorts, cutoffs and exclusions

All dates are `America/Sao_Paulo` local time.

| Cohort | Orders approved | Labels used | Orders | Late rate |
|---|---|---|---|---|
| Train | 2017-01-01 to 2018-01-01 (`train_end` − 30 days) | available by `train_end` = 2018-01-31 | 43,238 | 5.40% |
| Validation | 2018-02-01 to 2018-04-30 | available by `as_of` = 2018-06-29 | 20,230 | 12.58% |
| Test (untouched until final evaluation) | 2018-05-01 to 2018-06-30 | available by 2018-08-29 | 13,028 | 3.98% |

Exclusions and why:
- Orders approved before 2017-01-01: irregular launch period (266 orders).
- Orders approved in the last 30 days before `train_end` (maturity window): their labels are
  censored toward "on time" because late deliveries are reported later. The window was chosen
  by an ablation over 0/30/60 days on two validation folds (`docs/MODEL_DATA_DECISIONS.md`, §4).
- Orders whose outcome was not yet available at the relevant cutoff.

## Leakage controls

- Training orders are approved on/before `train_end` **and** their labels are available
  on/before `train_end`; validation and test labels are available on/before their `as_of`.
- Features are computed only from data available at approval; `build_features` filters on
  `approved_at <= as_of` and attaches labels only when `available_at <= as_of`.
- The test period was not used for model selection, hyperparameters or the maturity window,
  and nothing was changed after the test evaluation.
- Preprocessing is fitted on the training cohort only, inside one scikit-learn `Pipeline`
  that is saved with the model.
- PostgreSQL integration tests check that orders with late labels, orders inside the maturity
  window and validation orders without available labels never enter the wrong cohort
  (`tests/test_model.py`).

## Approaches

| Approach | Preprocessing | Model |
|---|---|---|
| Baseline | none | constant training late rate (`DummyClassifier(strategy="prior")`) |
| Logistic regression (selected) | median impute; `log1p` + scaling on price, freight, weight, payment; spline on `promise_days`; scaling on other numeric; one-hot with rare categories (< 50 rows) grouped and unseen categories mapped to "infrequent" | `LogisticRegression(C=1.0)` |
| Histogram gradient boosting | median impute; ordinal encoding (unseen → −1) with native categorical support | `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0, early_stopping=False)` |

No class weights are used, so probabilities keep the training base rate (Brier is a gate).
Selection rule: highest validation PR-AUC. Only scikit-learn 1.9.0 is used.

## Results

K = ceil(10% of N); ties are broken by ascending order ID.

**Validation (Feb–Apr 2018, N = 20,230, 2,545 late, 12.58%)**

| Model | recall@10% | precision@10% | PR-AUC (AP) | Brier |
|---|---|---|---|---|
| Baseline | 0.103 | 0.129 | 0.126 | 0.1151 |
| **Logistic regression** | **0.286** | **0.359** | **0.276** | **0.1089** |
| Histogram gradient boosting | 0.242 | 0.304 | 0.243 | 0.1098 |

**Test, final evaluation run once (May–Jun 2018, N = 13,028, 519 late, 3.98%)**

| Model | recall@10% | precision@10% | PR-AUC (AP) | Brier |
|---|---|---|---|---|
| Baseline (training late rate) | 0.089 | 0.035 | 0.040 | 0.0384 |
| **Logistic regression** `logistic_regression-c8952881a0ae` | **0.335** | **0.134** | **0.112** | **0.0369** |

Reviewing the riskiest 10% of orders finds about one third of all late orders on the test
period, versus about 9% for a random 10%.

## Calibration

| Cohort | Mean predicted risk | Observed late rate |
|---|---|---|
| Validation (Feb–Apr 2018) | 5.6% | 12.6% |
| Test (May–Jun 2018) | 4.8% | 4.0% |

Probabilities follow the training late rate (5.4%). They are close to observed rates in normal
periods and strongly under-predict in high-lateness periods such as Feb–Mar 2018. The ranking
remains useful in both cases. Use the score to prioritise, not as an exact probability, and
monitor Brier and the observed late rate in production.

## Lineage

| Item | Value |
|---|---|
| Model version | `logistic_regression-c8952881a0ae` |
| Model SHA256 | `c8952881a0ae9c65981817a41abefc5e2ef0635ca2bcd0f7a212941b9e2346fe` |
| Source | branch `feature/model-training`, commit `01f607e` (local worker run; cluster runs record `CI_COMMIT_SHA`) |
| Dataset identity | 26 ingestion receipts available by 2018-06-29, receipts SHA256 `aca4817f6f69b235e7134c78a0b94e9297aeb4d68ae5d90f4c6549d5e91e7940` |
| Feature contract | the 15 features above (SHA256 recorded in `release.json`) |
| Train cohort hash | `bc4989fe68a29d20d055e4164782d5765ee3f96a667492707123d81a576e3f4b` |
| Validation cohort hash | `609f4a5e3576645329fb5b70056e4b6faa446ec6fae20217c2eaaa1314ded566` |
| Test cohort hash | `6f8305a0d68171811ed0e7b52f092ed2509180a90ccbd3e424b26eed8c9c3236` |
| Software | Python 3.12, scikit-learn 1.9.0, pandas 3.0.5, numpy 2.5.3 (full list in `release.json`) |

Every candidate bundle (`model.joblib` + `release.json`) records these fields and is verified
by SHA256 before loading. The worker logs each candidate run and its exact bundle to MLflow and
registers accepted candidates without setting any alias (no promotion).

## Candidate decision

First candidate vs constant training-prevalence baseline on identical validation orders
(cohort hash `609f4a5e…`): recall@10% 0.286 ≥ 0.103, PR-AUC 0.276 ≥ 0.126 − 0.02,
Brier 0.1089 ≤ 0.1151 + 0.005. **Decision: accept.** Production promotion requires human
approval in CI. Reviewer: _pending_.

## Limitations

- Under-calibrated in high-lateness periods (see Calibration); the Feb–Mar 2018 spike and
  the Nov 2017 Black Friday peak have no close analogue in the training data.
- Validation (12.6% late) and test (4.0%) have very different base rates, so absolute metric
  values are not comparable across periods; compare models only on identical cohorts.
- Orders close to the 30-day maturity boundary may still miss some late labels; overall the
  training late rate matches the stricter 60-day window (5.40% vs 5.38%).
- 22 orders have a zero product weight (missing upstream) and 1.4% have an `unknown` category;
  both are kept as is.
- Features describe a single order only; no seller or route history is used.
- `monitor-train` mode is not implemented until `promiseops.monitor` exists.
- A production MLflow run in the team service is still to be recorded as evidence.
