"""Maturity-aware monitoring: feature drift on unique released orders and delayed-label performance.

Contract (docs/CONTRACTS.md, "Monitoring and retraining"):

* Drift needs at least 100 unique current orders in a seven-day feature window. Numeric features use PSI,
  categorical features total variation distance (TVD); 0.2 is a review threshold. Drift is persistent only when a
  feature is at or above the threshold in two distinct, nonoverlapping windows (the 7 days ending at ``as_of`` and
  the 7 days before them). An order counts once per window however often it was scored.
* Labels: predictions are retained 60 days; only outcomes available by ``as_of`` are used; at least 100 unique
  mature orders and both classes are needed. Without that, retraining is never recommended automatically.

``psi``, ``tvd`` and ``build_report`` are pure; ``collect_inputs`` reads PostgreSQL.
"""

from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd
from sqlalchemy import inspect, text

from .contracts import instant
from .data import FEATURE_COLUMNS, build_features
from .model.metrics import evaluate

SCHEMA_VERSION = "1.0"
CATEGORICAL = ["customer_state", "primary_seller_state", "primary_category", "primary_payment_type"]
NUMERIC = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL]

DRIFT_THRESHOLD = 0.2  # review threshold for PSI and TVD (value >= threshold counts as drift)
WINDOW_DAYS = 7
MIN_DRIFT_ORDERS = 100
MIN_LABELED_ORDERS = 100
RETENTION_DAYS = 60  # calendar days; predictions older than this are not evaluated
RANDOM_REVIEW_RECALL = 0.10  # recall@10% of a random review
RECALL_RATIO = 0.8  # degradation: recall below 80% of the validation reference
AP_DROP = 0.05
BRIER_RISE = 0.02
PSI_EPSILON = 1e-4
ROUND = 12  # compare rounded values so exact boundaries behave

REFERENCE_METRIC_KEYS = ("recall_at_10", "pr_auc", "brier")


def _proportions(counts):
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot compare an empty sample")
    return counts / total


def psi(reference, current, bins=10):
    """Population stability index; bins are quantiles of ``reference``, empty bins get ``PSI_EPSILON``."""
    ref = pd.Series(reference, dtype=float).dropna().to_numpy()
    cur = pd.Series(current, dtype=float).dropna().to_numpy()
    if ref.size == 0 or cur.size == 0:
        raise ValueError("psi needs non-empty reference and current samples")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    interior = edges[1:-1] if edges.size > 2 else edges[:1]  # constant reference: split at its value
    ref_bin = np.searchsorted(interior, ref, side="left")
    cur_bin = np.searchsorted(interior, cur, side="left")
    size = interior.size + 1
    p = np.maximum(_proportions(np.bincount(ref_bin, minlength=size).astype(float)), PSI_EPSILON)
    q = np.maximum(_proportions(np.bincount(cur_bin, minlength=size).astype(float)), PSI_EPSILON)
    return float(np.sum((q - p) * np.log(q / p)))


def tvd(reference, current):
    """Total variation distance between category frequencies (0 identical, 1 disjoint); nulls are one category."""
    ref = pd.Series(reference).astype(object).where(lambda s: s.notna(), "__missing__")
    cur = pd.Series(current).astype(object).where(lambda s: s.notna(), "__missing__")
    if ref.empty or cur.empty:
        raise ValueError("tvd needs non-empty reference and current samples")
    p, q = ref.value_counts(normalize=True), cur.value_counts(normalize=True)
    return float(0.5 * p.reindex(p.index.union(q.index), fill_value=0.0).sub(q, fill_value=0.0).abs().sum())


def _utc(series):
    return pd.to_datetime(series, utc=True)


def _windows(as_of):
    """Two nonoverlapping windows (start, end], older first."""
    return [
        ("previous", as_of - timedelta(days=2 * WINDOW_DAYS), as_of - timedelta(days=WINDOW_DAYS)),
        ("latest", as_of - timedelta(days=WINDOW_DAYS), as_of),
    ]


def _drift_section(reference_features, current, as_of):
    windows, frames = [], {}
    has_current = current is not None and len(current) > 0
    approved = _utc(current["approved_at"]) if has_current else None
    for name, start, end in _windows(as_of):
        if has_current:
            frame = current[(approved > start) & (approved <= end)].drop_duplicates("order_id", keep="first")
        else:
            frame = pd.DataFrame(columns=["order_id", *FEATURE_COLUMNS])
        frames[name] = frame
        windows.append(
            {
                "name": name,
                "start": start.isoformat(),
                "end": end.isoformat(),
                "unique_orders": len(frame),
                "sufficient": len(frame) >= MIN_DRIFT_ORDERS,
            }
        )
    usable = reference_features is not None and len(reference_features) > 0
    features, persistent = {}, []
    for column in FEATURE_COLUMNS:
        kind = "categorical" if column in CATEGORICAL else "numeric"
        entry = {
            "kind": kind,
            "metric": "tvd" if kind == "categorical" else "psi",
            "values": {},
            "drifted": {},
        }
        for window in windows:
            value = None
            if usable and window["sufficient"]:
                compare = tvd if kind == "categorical" else psi
                value = round(compare(reference_features[column], frames[window["name"]][column]), 6)
            entry["values"][window["name"]] = value
            entry["drifted"][window["name"]] = value is not None and round(value, ROUND) >= DRIFT_THRESHOLD
        entry["persistent"] = all(entry["drifted"].values())
        if entry["persistent"]:
            persistent.append(column)
        features[column] = entry
    return {
        "threshold": DRIFT_THRESHOLD,
        "min_orders": MIN_DRIFT_ORDERS,
        "reference_orders": len(reference_features) if usable else 0,
        "windows": windows,
        "windows_sufficient": bool(usable and all(w["sufficient"] for w in windows)),
        "features": features,
        "persistent": persistent,
    }


def _latest_predictions(predictions, as_of):
    """One prediction per order: the latest inside the retention window."""
    start = as_of - timedelta(days=RETENTION_DAYS)
    frame = predictions.copy()
    frame["_as_of"] = _utc(frame["as_of"])
    frame = frame[(frame["_as_of"] > start) & (frame["_as_of"] <= as_of)]
    sort = ["_as_of"]
    if "created_at" in frame:
        frame["_created"] = _utc(frame["created_at"])
        sort.append("_created")
    frame = frame.sort_values(sort, kind="mergesort")
    return start, frame.drop_duplicates("order_id", keep="last")


def _labels_section(predictions, released_outcomes, reference_metrics, as_of):
    empty_predictions = pd.DataFrame(columns=["order_id", "risk_probability", "as_of", "model_version"])
    start, latest = _latest_predictions(predictions if predictions is not None else empty_predictions, as_of)
    outcomes = (
        released_outcomes
        if released_outcomes is not None
        else pd.DataFrame(columns=["order_id", "late_label"])
    )
    if "available_at" in outcomes:
        outcomes = outcomes[_utc(outcomes["available_at"]) <= as_of]
    outcomes = outcomes.drop_duplicates("order_id", keep="first")
    mature = latest.merge(outcomes[["order_id", "late_label"]], on="order_id", how="inner")
    n = len(mature)
    positives = int(mature["late_label"].astype(int).sum()) if n else 0
    sufficient = n >= MIN_LABELED_ORDERS and 0 < positives < n
    versions = {}
    if n and "model_version" in mature:
        versions = {str(k): int(v) for k, v in mature["model_version"].value_counts().items()}
    section = {
        "window": {"start": start.isoformat(), "end": as_of.isoformat(), "retention_days": RETENTION_DAYS},
        "predicted_orders": len(latest),
        "unique_mature_orders": n,
        "positives": positives,
        "min_orders": MIN_LABELED_ORDERS,
        "sufficient": sufficient,
        "model_versions": versions,
        "metrics": None,
        "reference": reference_metrics,
        "deltas": None,
    }
    if sufficient:
        current = evaluate(mature["order_id"], mature["late_label"].astype(int), mature["risk_probability"])
        section["metrics"] = {
            key: (int(value) if key in ("n", "late", "k") else float(value)) for key, value in current.items()
        }
        if reference_metrics:
            section["deltas"] = {
                key: float(current[key] - reference_metrics[key])
                for key in REFERENCE_METRIC_KEYS
                if reference_metrics.get(key) is not None
            }
    return section


def _reasons(drift, labels):
    """Exact retraining triggers with their counts (only evaluated when labels are sufficient)."""
    metrics, reference = labels["metrics"], labels["reference"] or {}
    n, positives = labels["unique_mature_orders"], labels["positives"]
    tail = f"{n} unique mature orders, {positives} late, K={metrics['k']}"
    reasons = []
    if drift["persistent"] and drift["windows_sufficient"]:
        counts = [w["unique_orders"] for w in drift["windows"]]
        reasons.append(
            f"persistent drift: {len(drift['persistent'])} feature(s) at or above {DRIFT_THRESHOLD} in both "
            f"7-day windows ({', '.join(drift['persistent'])}); {counts[0]} and {counts[1]} unique orders in "
            f"the windows; {n} unique mature orders, {positives} late"
        )
    recall = metrics["recall_at_10"]
    if round(recall, ROUND) < RANDOM_REVIEW_RECALL:
        reasons.append(
            f"recall@10% {recall:.4f} is below the {RANDOM_REVIEW_RECALL:.2f} random-review baseline ({tail})"
        )
    ref_recall = reference.get("recall_at_10")
    if ref_recall is not None and round(recall, ROUND) < round(RECALL_RATIO * ref_recall, ROUND):
        reasons.append(
            f"recall@10% {recall:.4f} is below 80% of the validation reference {ref_recall:.4f} "
            f"(limit {RECALL_RATIO * ref_recall:.4f}; {tail})"
        )
    ref_ap = reference.get("pr_auc")
    if ref_ap is not None and round(ref_ap - metrics["pr_auc"], ROUND) > AP_DROP:
        reasons.append(
            f"average precision {metrics['pr_auc']:.4f} is {ref_ap - metrics['pr_auc']:.4f} below the "
            f"validation reference {ref_ap:.4f} (limit {AP_DROP}; {tail})"
        )
    ref_brier = reference.get("brier")
    if ref_brier is not None and round(metrics["brier"] - ref_brier, ROUND) > BRIER_RISE:
        reasons.append(
            f"Brier {metrics['brier']:.4f} is {metrics['brier'] - ref_brier:.4f} above the validation "
            f"reference {ref_brier:.4f} (limit {BRIER_RISE}; {tail})"
        )
    return reasons


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value


def build_report(predictions, released_outcomes, reference, *, as_of):
    """Monitoring report as a JSON-serializable dict.

    Inputs (all pure data, no database):

    ``predictions``: DataFrame of stored predictions with ``order_id``, ``risk_probability``, ``as_of`` and
    optionally ``model_version``, ``created_at``. Duplicates (retries, rescores) are allowed: only the latest
    prediction per order inside the 60-day retention window counts.

    ``released_outcomes``: DataFrame with ``order_id`` and ``late_label`` (0/1) for orders whose outcome was
    available by ``as_of``; an optional ``available_at`` column is re-checked against ``as_of``.

    ``reference``: ``None`` (no incumbent: the report says ``no_reference`` and recommends nothing) or a dict with
    ``model_version``; ``features`` (DataFrame of the reference cohort features, or None); ``metrics`` (the
    recorded validation ``recall_at_10``, ``pr_auc``, ``brier``, or None); ``current`` (DataFrame with
    ``order_id``, ``approved_at`` and the feature columns for orders released in the last 14 days; it is split into
    the two nonoverlapping seven-day windows ending at ``as_of`` here).
    """
    as_of = instant(as_of)
    if reference is None:
        return {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of.isoformat(),
            "status": "no_reference",
            "model_version": None,
            "drift": None,
            "labels": None,
            "sufficient": {"drift_windows": False, "labels": False},
            "retrain_recommended": False,
            "reasons": [],
            "notes": ["no incumbent release to monitor against; nothing is recommended"],
        }

    drift = _drift_section(reference.get("features"), reference.get("current"), as_of)
    labels = _labels_section(predictions, released_outcomes, reference.get("metrics"), as_of)

    notes = []
    if drift["reference_orders"] == 0:
        notes.append(
            "no reference feature sample (release cutoffs or validation-period orders missing): drift not computed"
        )
    else:
        for window in drift["windows"]:
            if not window["sufficient"]:
                notes.append(
                    f"drift window {window['name']} has {window['unique_orders']} unique orders "
                    f"(need at least {MIN_DRIFT_ORDERS})"
                )
    if not labels["sufficient"]:
        notes.append(
            f"labels insufficient: {labels['unique_mature_orders']} unique mature orders with "
            f"{labels['positives']} late (need at least {MIN_LABELED_ORDERS} and both classes); "
            "automatic retraining is suppressed"
        )
    if labels["sufficient"] and not labels["reference"]:
        notes.append("no recorded validation metrics: degradation versus the reference was not checked")

    reasons = _reasons(drift, labels) if labels["sufficient"] else []
    report = {
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of.isoformat(),
        "status": "ok",
        "model_version": reference.get("model_version"),
        "drift": drift,
        "labels": labels,
        "sufficient": {"drift_windows": drift["windows_sufficient"], "labels": labels["sufficient"]},
        "retrain_recommended": bool(reasons),
        "reasons": reasons,
        "notes": notes,
    }
    return _jsonable(report)


def reference_metrics(release):
    """Recorded validation reference of a release: gate.candidate, else the chosen approach's metrics."""
    source = (release.get("gate") or {}).get("candidate")
    if not source:
        source = (release.get("metrics") or {}).get(release.get("approach"))
    if not source:
        return None
    found = {key: float(source[key]) for key in REFERENCE_METRIC_KEYS if source.get(key) is not None}
    return found or None


_ORDER_WINDOW = text(
    "SELECT order_id, approved_at FROM orders WHERE approved_at > :lo AND approved_at <= :hi"
)
_PREDICTIONS = text(
    "SELECT request_id, order_id, risk_probability, model_version, as_of, source, created_at "
    "FROM predictions WHERE as_of > :lo AND as_of <= :hi"
)


def _orders_with_features(engine, lo, hi, *, feature_as_of):
    with engine.connect() as conn:
        orders = pd.DataFrame(conn.execute(_ORDER_WINDOW, {"lo": lo, "hi": hi}).mappings().all())
    if orders.empty:
        return pd.DataFrame(columns=["order_id", "approved_at", *FEATURE_COLUMNS])
    features = build_features(engine, orders["order_id"].tolist(), as_of=feature_as_of.isoformat())
    return features.merge(orders, on="order_id", how="left")


def collect_inputs(engine, *, as_of, reference_release):
    """Read the database into ``build_report`` keyword inputs (everything except ``as_of``).

    Reference features: orders approved in the validation period of ``reference_release["cutoffs"]``. Current
    windows: orders released in the 14 days ending at ``as_of``. Predictions: stored predictions scored in the
    60 days before ``as_of``, with labels only for outcomes available by ``as_of``.
    """
    as_of = instant(as_of)
    cutoffs = reference_release.get("cutoffs") or {}
    reference_features = None
    if cutoffs.get("train_end") and cutoffs.get("validation_end"):
        reference_features = _orders_with_features(
            engine,
            instant(cutoffs["train_end"]),
            instant(cutoffs["validation_end"]),
            feature_as_of=instant(cutoffs.get("as_of") or cutoffs["validation_end"]),
        )
    current = _orders_with_features(
        engine, as_of - timedelta(days=2 * WINDOW_DAYS), as_of, feature_as_of=as_of
    )

    predictions = pd.DataFrame(
        columns=[
            "request_id",
            "order_id",
            "risk_probability",
            "model_version",
            "as_of",
            "source",
            "created_at",
        ]
    )
    if inspect(engine).has_table("predictions"):
        with engine.connect() as conn:
            rows = (
                conn.execute(_PREDICTIONS, {"lo": as_of - timedelta(days=RETENTION_DAYS), "hi": as_of})
                .mappings()
                .all()
            )
        if rows:
            predictions = pd.DataFrame(rows)
    ids = predictions["order_id"].drop_duplicates().tolist()
    labeled = build_features(engine, ids, as_of=as_of.isoformat(), labeled=True)

    return {
        "predictions": predictions,
        "released_outcomes": labeled[["order_id", "late_label"]],
        "reference": {
            "model_version": reference_release.get("model_version"),
            "features": reference_features,
            "metrics": reference_metrics(reference_release),
            "current": current,
        },
    }
