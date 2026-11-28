"""Fit the baseline and both approaches on mature labels, then compare a candidate with a champion."""

from __future__ import annotations

from ..data import FEATURE_COLUMNS
from .cohorts import (
    _TRAIN_IDS,
    _VALIDATION_IDS,
    MATURITY_DAYS,
    TRAIN_START,
    _query_ids,
    check_cohort,
    cohort_hash,
    cohort_summary,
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
from .pipelines import APPROACHES, make_baseline


def train_candidate(
    connection, *, train_end, validation_end, as_of, maturity_days=MATURITY_DAYS, train_start=TRAIN_START
):
    """Fit the baseline and two approaches on mature labels and score them on validation."""
    cutoffs = resolve_cutoffs(
        train_end, validation_end, as_of, maturity_days=maturity_days, train_start=train_start
    )

    train_ids = _query_ids(
        connection, _TRAIN_IDS, {key: cutoffs[key] for key in ("train_start", "mature_cutoff", "train_end")}
    )
    validation_ids = _query_ids(
        connection, _VALIDATION_IDS, {key: cutoffs[key] for key in ("train_end", "validation_end", "as_of")}
    )

    # Resolved through the package so that `promiseops.model.load_cohort` stays the one seam
    # (the review tests spy on it).
    from . import load_cohort

    train = load_cohort(connection, train_ids, as_of=cutoffs["train_end"])
    validation = load_cohort(connection, validation_ids, as_of=cutoffs["as_of"])
    check_cohort(train, "train")
    check_cohort(validation, "validation")

    X_train, y_train = train[FEATURE_COLUMNS], train["late_label"].astype(int)

    baseline = make_baseline().fit(X_train, y_train)
    results = {
        "baseline": evaluate(validation["order_id"], validation["late_label"], score(baseline, validation))
    }
    models = {"baseline": baseline}
    for name, factory in APPROACHES.items():
        model = factory().fit(X_train, y_train)
        models[name] = model
        results[name] = evaluate(validation["order_id"], validation["late_label"], score(model, validation))

    best = max(APPROACHES, key=lambda name: results[name]["pr_auc"])
    return {
        "approach": best,
        "model": models[best],
        "baseline": baseline,
        "models": models,
        "metrics": results,
        "cutoffs": {key: value.isoformat() for key, value in cutoffs.items()},
        "maturity_days": maturity_days,
        "train": cohort_summary(train),
        "validation": cohort_summary(validation),
        "validation_cohort": validation,
    }


def compare_candidate(candidate, champion, cohort):
    """Score both models on the same validation orders and apply the public gates."""
    check_cohort(cohort, "comparison")
    candidate_metrics = evaluate(cohort["order_id"], cohort["late_label"], score(candidate, cohort))
    champion_metrics = evaluate(cohort["order_id"], cohort["late_label"], score(champion, cohort))
    gates = gate_results(candidate_metrics, champion_metrics)
    return {
        "decision": "accept" if all(gates.values()) else "reject",
        "gates": gates,
        "candidate": candidate_metrics,
        "champion": champion_metrics,
        "cohort_hash": cohort_hash(cohort["order_id"].tolist()),
        "thresholds": {
            "recall_at_10": RECALL_TOLERANCE,
            "pr_auc": PR_AUC_TOLERANCE,
            "brier": BRIER_TOLERANCE,
        },
    }
