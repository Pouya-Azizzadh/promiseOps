"""Contract metrics, scoring and the public release gates."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

from ..data import FEATURE_COLUMNS
from .cohorts import InsufficientCohort

# Public reference gates.
RECALL_TOLERANCE = 0.0
PR_AUC_TOLERANCE = 0.02
BRIER_TOLERANCE = 0.005

GATE_DECIMALS = 12  # compare rounded values so "at most 0.02 lower" is exact at the boundary


def evaluate(order_ids, y_true, risk):
    """Contract metrics: recall/precision at the top 10%, average precision, Brier."""
    frame = pd.DataFrame(
        {
            "order_id": list(order_ids),
            "y": np.asarray(y_true, dtype=int),
            "risk": np.asarray(risk, dtype=float),
        }
    )
    n = len(frame)
    positives = int(frame["y"].sum())
    if n == 0 or positives == 0 or positives == n:
        raise InsufficientCohort(f"cannot evaluate: n={n}, late={positives}")
    k = max(1, (n + 9) // 10)  # ceil(0.1 * n) in integer arithmetic
    ranked = frame.sort_values(["risk", "order_id"], ascending=[False, True], kind="mergesort")
    hits = int(ranked["y"].iloc[:k].sum())
    return {
        "n": n,
        "late": positives,
        "prevalence": positives / n,
        "k": k,
        "recall_at_10": hits / positives,
        "precision_at_10": hits / k,
        "pr_auc": float(average_precision_score(frame["y"], frame["risk"])),
        "brier": float(brier_score_loss(frame["y"], frame["risk"])),
    }


def score(model, frame):
    return model.predict_proba(frame[FEATURE_COLUMNS])[:, 1]


def _r(value):
    return round(float(value), GATE_DECIMALS)


def gate_results(candidate_metrics, champion_metrics):
    """Per-metric pass/fail of the candidate against the champion on the same cohort."""
    return {
        "recall_at_10": _r(candidate_metrics["recall_at_10"])
        >= _r(champion_metrics["recall_at_10"] - RECALL_TOLERANCE),
        "pr_auc": _r(candidate_metrics["pr_auc"]) >= _r(champion_metrics["pr_auc"] - PR_AUC_TOLERANCE),
        "brier": _r(candidate_metrics["brier"]) <= _r(champion_metrics["brier"] + BRIER_TOLERANCE),
    }
