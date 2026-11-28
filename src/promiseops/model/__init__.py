"""Candidate training, evaluation and release gates for PromiseOps.

Decisions referenced here are documented in docs/MODEL_DATA_DECISIONS.md.
"""

from .cohorts import (
    _TRAIN_IDS,
    _VALIDATION_IDS,
    ID_CHUNK,
    MATURITY_DAYS,
    MIN_COHORT,
    TRAIN_START,
    InsufficientCohort,
    _query_ids,
    check_cohort,
    cohort_hash,
    cohort_summary,
    load_cohort,
    resolve_cutoffs,
)
from .metrics import (
    BRIER_TOLERANCE,
    PR_AUC_TOLERANCE,
    RECALL_TOLERANCE,
    evaluate,
    gate_results,
    score,
)
from .pipelines import (
    APPROACHES,
    CATEGORICAL,
    NUMERIC,
    OTHER_NUMERIC,
    RANDOM_STATE,
    SKEWED,
    SPLINE,
    make_baseline,
    make_hgb,
    make_logistic,
)
from .training import compare_candidate, train_candidate

__all__ = [
    "APPROACHES",
    "BRIER_TOLERANCE",
    "CATEGORICAL",
    "ID_CHUNK",
    "MATURITY_DAYS",
    "MIN_COHORT",
    "NUMERIC",
    "OTHER_NUMERIC",
    "PR_AUC_TOLERANCE",
    "RANDOM_STATE",
    "RECALL_TOLERANCE",
    "SKEWED",
    "SPLINE",
    "TRAIN_START",
    "_TRAIN_IDS",
    "_VALIDATION_IDS",
    "InsufficientCohort",
    "_query_ids",
    "check_cohort",
    "cohort_hash",
    "cohort_summary",
    "compare_candidate",
    "evaluate",
    "gate_results",
    "load_cohort",
    "make_baseline",
    "make_hgb",
    "make_logistic",
    "resolve_cutoffs",
    "score",
    "train_candidate",
]
