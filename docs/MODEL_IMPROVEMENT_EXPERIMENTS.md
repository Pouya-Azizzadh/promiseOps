# PromiseOps — Model Improvement Experiments

**Status:** Completed exploratory experiments; no production model change recommended  
**Evaluation:** Fixed temporal validation cohort, 20,230 orders  
**Training cohort:** 43,238 orders  
**Primary metric:** PR-AUC (higher is better)  
**Secondary metrics:** Recall@10% (higher is better), Brier score (lower is better)

## Executive summary

We evaluated feature engineering, leakage-aware historical seller features, individual seller-feature ablations, and temporal hyperparameter tuning against the current Logistic Regression baseline. **None of the tested candidates improved PR-AUC on the official validation cohort.** The current model, Logistic Regression with `C=1`, remains the recommended model. Several candidates modestly improved Brier score, but they reduced ranking quality, which is important for prioritizing orders at risk of late delivery.

These are observational results from the fixed validation cohort, not evidence that every possible feature or parameter configuration has been exhausted. No production training, feature-generation, or serving code was changed as part of these exploratory runs.

## Data, evaluation protocol, and reproducibility

- **Prediction time:** Order approval (`approved_at`). Features should only use information available by the approval timestamp.
- **Train end:** `2018-01-31T23:59:59-03:00`.
- **Validation end:** `2018-04-30T23:59:59-03:00`.
- **As-of timestamp:** `2018-06-29T23:59:59-03:00`.
- **Label maturity window:** 30 days (project default).
- **Train size:** 43,238 orders; **validation size:** 20,230 orders.
- **Reference implementation:** `src/promiseops/model/training.py`, `src/promiseops/model/cohorts.py`, `src/promiseops/model/pipelines.py`, and `src/promiseops/model/metrics.py`.
- **Baseline:** Logistic Regression, `C=1`, existing preprocessing and feature set.
- **Execution environment:** Prepared course Docker toolbox, connected to the project PostgreSQL container. The experiments were run as separate scripts and wrote outputs under `diagnostics-output/`.

The official validation cohort was kept fixed for all comparisons. For the hyperparameter experiment, candidate selection was performed on an **inner chronological split** before evaluation on the official validation cohort.

## 1. Derived order-level features

Five engineered features were evaluated together:

- `freight_price_ratio`
- `weight_per_item`
- `price_per_item`
- `payment_price_ratio`
- `approval_month`

| Candidate | PR-AUC ↑ | Recall@10% ↑ | Brier ↓ |
|---|---:|---:|---:|
| Original Logistic Regression | **0.27600** | **0.28566** | **0.10891** |
| Five engineered features | 0.26012 | 0.27348 | 0.11565 |

**Finding:** Adding all five features worsened all three reported metrics. This does not establish that each feature is individually harmful; no order-level ablation was performed in this phase.

## 2. Historical seller features

We evaluated seller history features intended to be computed using information available **before each target order's approval**. In particular, historical late outcomes must only contribute when their `available_at` timestamp precedes the target order's approval. This is necessary to prevent target-time leakage.

The four tested features were:

- `seller_previous_orders`
- `seller_previous_labeled_orders`
- `seller_previous_late_rate`
- `seller_history_confidence`

The historical extraction returned **71,728 seller-order history rows**.

| Candidate | PR-AUC ↑ | Recall@10% ↑ | Brier ↓ |
|---|---:|---:|---:|
| Original Logistic Regression | **0.27600** | **0.28566** | 0.10891 |
| All four seller-history features | 0.26133 | 0.26365 | **0.10808** |

**Finding:** The combined seller-history model improved Brier score slightly, but reduced both PR-AUC and Recall@10%.

### Seller history coverage

| Coverage statistic | Train | Validation |
|---|---:|---:|
| Orders with no previous seller orders | 3.62% | 2.05% |
| Orders with no previous known outcomes | 8.49% | 5.37% |
| Orders with at least 5 known outcomes | 79.41% | 88.17% |
| Orders with at least 20 known outcomes | 59.20% | 73.79% |
| Median previous seller orders | 41 | 86 |
| Median previous known outcomes | 31 | 71 |

**Interpretation:** Historical coverage is substantial for most orders. The results do not support attributing the performance decrease solely to missing history. Historical feature definitions and point-in-time joins should still be audited before any production use.

## 3. Seller feature ablation

Each seller-history feature was evaluated individually using the same official cohorts.

| Added feature | PR-AUC ↑ | Recall@10% ↑ | Brier ↓ |
|---|---:|---:|---:|
| **None (original)** | **0.27600** | **0.28566** | 0.10891 |
| `seller_previous_orders` | 0.26188 | 0.25776 | **0.10796** |
| `seller_previous_labeled_orders` | 0.26289 | 0.26444 | 0.10803 |
| `seller_previous_late_rate` | 0.26993 | 0.28055 | 0.10843 |
| `seller_history_confidence` | 0.27495 | 0.28330 | 0.10878 |
| All four features | 0.26133 | 0.26365 | 0.10808 |

**Finding:** No individual seller feature improved PR-AUC. `seller_history_confidence` was closest to the baseline in ranking quality; `seller_previous_late_rate` was the next strongest seller-history candidate. Counts of prior orders improved Brier score but substantially reduced ranking performance.

## 4. Temporal hyperparameter tuning

The tuning experiment evaluated **14 configurations**:

- Logistic Regression at `C ∈ {0.03, 0.1, 0.3, 1, 3}` (5 configurations).
- Logistic Regression with all four seller-history features at the same five `C` values (5 configurations).
- HistGradientBoosting at four combinations of `max_leaf_nodes ∈ {15, 31}` and `min_samples_leaf ∈ {50, 100}` (4 configurations).

### Inner chronological selection

- Inner training: **21,877** orders, late rate **3.36%**.
- Inner validation: **17,106** orders, late rate **8.10%**.
- Selected configurations by inner PR-AUC:
  - Original features: `logistic_C_3` (inner PR-AUC **0.11117**).
  - Seller-history features: `logistic_seller_C_3` (inner PR-AUC **0.11167**).
  - HGB: `hgb_leaves_15_minleaf_50` (inner PR-AUC **0.10897**).

### Official validation results

| Candidate | PR-AUC ↑ | Recall@10% ↑ | Brier ↓ |
|---|---:|---:|---:|
| **Original Logistic Regression, C=1** | **0.27600** | **0.28566** | 0.10891 |
| Logistic Regression, C=3 | 0.27557 | **0.28566** | 0.10885 |
| Logistic + seller history, C=3 | 0.26124 | 0.26405 | **0.10808** |
| HGB, 15 leaves, min leaf 50 | 0.25182 | 0.26051 | 0.10932 |

**Finding:** The selected `C=3` Logistic Regression was very close to the original model but did not improve PR-AUC. The seller-history and HGB candidates had lower PR-AUC. The difference in late-label prevalence between the inner train and validation splits reinforces the need to examine temporal distribution shift; PR-AUC values across different cohorts should not be compared without considering prevalence.

## Consolidated results

| Experiment | Best/relevant candidate | Official PR-AUC ↑ | Recall@10% ↑ | Brier ↓ |
|---|---|---:|---:|---:|
| Reference | Original Logistic Regression, C=1 | **0.27600** | **0.28566** | 0.10891 |
| Derived order features | Five new features together | 0.26012 | 0.27348 | 0.11565 |
| Seller history | Four historical features together | 0.26133 | 0.26365 | 0.10808 |
| Seller ablation | Seller history confidence only | 0.27495 | 0.28330 | 0.10878 |
| Temporal tuning | Logistic Regression, C=3 | 0.27557 | 0.28566 | 0.10885 |
| Temporal tuning | Logistic + seller history, C=3 | 0.26124 | 0.26405 | 0.10808 |
| Temporal tuning | HGB, 15 leaves, min leaf 50 | 0.25182 | 0.26051 | 0.10932 |

## Decision

**Keep the existing Logistic Regression (`C=1`) model and its production feature pipeline unchanged.** None of the evaluated modifications improved the primary PR-AUC metric on the fixed official validation cohort. A slightly better Brier score alone is insufficient to justify replacing the model when the operational priority is risk ranking.

## Limitations and next steps

1. **Temporal robustness:** Compare expanding-window training, recent-only windows, and recency-weighted training. Select settings on historical/inner chronological folds and reserve a later cohort for final evaluation.
2. **Point-in-time correctness:** Audit the seller-history SQL and joins for strict approval-time availability and for consistency between training and serving. No production readiness claim is made for experimental seller features.
3. **Feature isolation:** Consider ablations of the five derived order-level features if further exploration is justified.
4. **Statistical uncertainty:** Estimate uncertainty (e.g., order-level bootstrap intervals) for small PR-AUC differences before treating them as meaningful.
5. **Monitoring:** Track monthly label prevalence, PR-AUC, Recall@10%, and Brier score to detect temporal changes.
6. **Reproducibility:** Keep experimental scripts and output reports accessible in the team workflow, while avoiding accidental commits of large prediction CSVs or environment-specific artifacts.

## Experiment commands and artifacts

All experiments were executed with the prepared course toolbox and `PYTHONPATH=/app/src`, using the `promiseops-postgres` container network. The following scripts were run from the project root:

```text
experiment_features_fixed.py      -> diagnostics-output/feature-experiment
experiment_seller_history.py      -> diagnostics-output/seller-history
experiment_seller_ablation.py     -> diagnostics-output/seller-ablation
experiment_temporal_tuning.py     -> diagnostics-output/temporal-tuning
```

These paths describe **local exploratory artifacts**; their presence in the Git repository is not assumed. Numerical results in this report are taken from the experiment terminal outputs.
