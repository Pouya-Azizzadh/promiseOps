"""Temporal cohorts for training and validation: cutoffs, queries, loading and checks.

Decisions referenced here are documented in docs/MODEL_DATA_DECISIONS.md.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta

import pandas as pd
from sqlalchemy import text

from ..contracts import instant
from ..data import FEATURE_COLUMNS, build_features

# Cohort rules (decisions #3, #5).
TRAIN_START = "2017-01-01T00:00:00-03:00"
MATURITY_DAYS = 30
MIN_COHORT = 100
ID_CHUNK = 5_000  # cohort batch size; build_features also chunks internally (65,535-parameter limit).


class InsufficientCohort(ValueError):
    """Raised when a cohort is too small or has a single class; metrics are not fabricated."""


_TRAIN_IDS = text("""
    SELECT o.order_id
    FROM orders o
    JOIN outcomes ou ON ou.order_id = o.order_id
    WHERE o.approved_at >= :train_start
      AND o.approved_at <= :mature_cutoff
      AND ou.available_at <= :train_end
    ORDER BY o.order_id
""")

_VALIDATION_IDS = text("""
    SELECT o.order_id
    FROM orders o
    JOIN outcomes ou ON ou.order_id = o.order_id
    WHERE o.approved_at > :train_end
      AND o.approved_at <= :validation_end
      AND ou.available_at <= :as_of
    ORDER BY o.order_id
""")


def _query_ids(connection, statement, params):
    engine = getattr(connection, "engine", connection)
    with engine.connect() as conn:
        return [row[0] for row in conn.execute(statement, params)]


def load_cohort(connection, order_ids, *, as_of):
    """Labelled features for the given orders, in chunks, sorted by order_id."""
    parts = [
        build_features(connection, order_ids[i : i + ID_CHUNK], as_of=as_of, labeled=True)
        for i in range(0, len(order_ids), ID_CHUNK)
    ]
    if not parts:
        return pd.DataFrame(columns=["order_id", *FEATURE_COLUMNS, "late_label"])
    frame = pd.concat(parts, ignore_index=True)
    return frame.sort_values("order_id", kind="mergesort").reset_index(drop=True)


def check_cohort(frame, name):
    n = len(frame)
    positives = int(frame["late_label"].sum()) if n else 0
    if n < MIN_COHORT or positives == 0 or positives == n:
        raise InsufficientCohort(f"{name} cohort is insufficient: n={n}, late={positives}")


def cohort_hash(order_ids):
    return hashlib.sha256("\n".join(sorted(order_ids)).encode()).hexdigest()


def cohort_summary(frame):
    return {
        "n": len(frame),
        "late": int(frame["late_label"].sum()),
        "prevalence": float(frame["late_label"].mean()),
        "cohort_hash": cohort_hash(frame["order_id"].tolist()),
    }


def resolve_cutoffs(
    train_end, validation_end, as_of, *, maturity_days=MATURITY_DAYS, train_start=TRAIN_START
):
    cutoffs = {
        "train_start": instant(train_start),
        "train_end": instant(train_end),
        "validation_end": instant(validation_end),
        "as_of": instant(as_of),
    }
    if not cutoffs["train_end"] < cutoffs["validation_end"] <= cutoffs["as_of"]:
        raise ValueError("cutoffs must satisfy train_end < validation_end <= as_of")
    cutoffs["mature_cutoff"] = cutoffs["train_end"] - timedelta(days=maturity_days)
    if cutoffs["mature_cutoff"] <= cutoffs["train_start"]:
        raise ValueError("maturity window leaves no training period after train_start")
    return cutoffs
