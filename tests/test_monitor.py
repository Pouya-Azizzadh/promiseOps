"""Monitoring math and report rules without a database."""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from test_bundle import frame

from promiseops import monitor as mon
from promiseops.contracts import instant
from promiseops.data import FEATURE_COLUMNS
from promiseops.model.metrics import evaluate

AS_OF = "2018-06-29T23:59:59-03:00"
AS_OF_DT = instant(AS_OF)


def approx(value, expected=0.0):
    return value == pytest.approx(expected, abs=1e-9)


def test_psi_identical_is_zero_and_known_value():
    x = np.arange(100.0)
    assert approx(mon.psi(x, x), 0.0)
    # two quantile bins, 50/50 in the reference; 80/20 now: 0.3*ln(1.6) - 0.3*ln(0.4)
    current = np.r_[np.zeros(80), np.full(20, 99.0)]
    expected = 0.3 * np.log(1.6) - 0.3 * np.log(0.4)
    assert mon.psi(x, current, bins=2) == pytest.approx(expected)


def test_psi_empty_bins_use_epsilon_and_stay_finite():
    x = np.arange(100.0)
    value = mon.psi(x, np.full(50, 1000.0))
    assert np.isfinite(value) and value > mon.DRIFT_THRESHOLD
    assert np.isfinite(mon.psi(np.full(30, 5.0), np.full(30, 7.0)))  # constant reference
    with pytest.raises(ValueError):
        mon.psi([], [1.0])


def test_tvd_known_values():
    assert approx(mon.tvd(["a", "b"] * 5, ["a", "b"] * 7), 0.0)
    assert mon.tvd(["a"] * 10, ["b"] * 10) == 1.0  # disjoint categories
    assert mon.tvd(["a"] * 6 + ["b"] * 4, ["a"] * 3 + ["b"] * 7) == pytest.approx(0.3)
    assert mon.tvd(["a", None], ["a", "a"]) == pytest.approx(0.5)


# -- report scenarios ---------------------------------------------------------------------------------------------


def reference_features(n=400):
    return frame(n, seed=1)[["order_id", *FEATURE_COLUMNS]]


def window_frame(n, days_before, seed, id_prefix, drift=False):
    data = frame(n, seed=seed)[["order_id", *FEATURE_COLUMNS]].copy()
    data["order_id"] = [f"{id_prefix}{i:04d}" for i in range(n)]
    data["approved_at"] = AS_OF_DT - timedelta(days=days_before, hours=1)
    if drift:
        data["promise_days"] = data["promise_days"] + 200
        data["customer_state"] = "AC"
    return data


def current(latest_n=150, previous_n=150, latest_drift=False, previous_drift=False):
    return pd.concat(
        [
            window_frame(previous_n, 10, 2, "p", previous_drift),
            window_frame(latest_n, 3, 3, "l", latest_drift),
        ],
        ignore_index=True,
    )


def labeled(n=200, late=40, hits=20, duplicates=1):
    """n mature orders, `late` of them late; `hits` of the late ones in the top 10% (K = ceil(n/10))."""
    k = -(-n // 10)
    top = list(range(hits)) + list(range(k, k + late - hits))  # indexes of late orders by risk rank
    label = np.zeros(n, dtype=int)
    label[top] = 1
    ids = [f"m{i:04d}" for i in range(n)]
    risk = np.linspace(0.9, 0.1, n)
    preds = pd.DataFrame(
        {
            "order_id": ids,
            "risk_probability": risk,
            "as_of": AS_OF_DT - timedelta(days=5),
            "model_version": "m-1",
        }
    )
    preds = pd.concat([preds] * duplicates, ignore_index=True)
    return preds, pd.DataFrame({"order_id": ids, "late_label": label})


def reference_for(preds, outcomes, cur=None, **override):
    merged = preds.drop_duplicates("order_id").merge(outcomes, on="order_id")
    m = evaluate(merged["order_id"], merged["late_label"], merged["risk_probability"])
    metrics = {key: m[key] for key in mon.REFERENCE_METRIC_KEYS} | override
    return {
        "model_version": "m-1",
        "features": reference_features(),
        "metrics": metrics,
        "current": cur if cur is not None else current(),
    }


def report(preds, outcomes, ref):
    result = mon.build_report(preds, outcomes, ref, as_of=AS_OF)
    json.dumps(result)  # must be serializable
    return result


def test_healthy_report_recommends_nothing():
    preds, outcomes = labeled()
    result = report(preds, outcomes, reference_for(preds, outcomes))
    assert result["retrain_recommended"] is False and result["reasons"] == []
    assert result["labels"]["unique_mature_orders"] == 200
    assert result["labels"]["metrics"]["recall_at_10"] == 0.5
    assert result["sufficient"] == {"drift_windows": True, "labels": True}
    assert {w["unique_orders"] for w in result["drift"]["windows"]} == {150}
    assert result["drift"]["persistent"] == []
    assert set(result) >= {"schema_version", "as_of", "model_version", "drift", "labels", "reasons"}


def test_no_reference():
    result = mon.build_report(None, None, None, as_of=AS_OF)
    assert result["status"] == "no_reference" and result["retrain_recommended"] is False


def test_psi_threshold_boundary_categorical_tvd():
    ref = reference_features(100)
    ref["primary_category"] = ["A"] * 60 + ["B"] * 40
    preds, outcomes = labeled()

    def drifted(a_count):
        cur = current(100, 100)
        cur["primary_category"] = (["A"] * a_count + ["B"] * (100 - a_count)) * 2  # both windows
        reference = reference_for(preds, outcomes, cur) | {"features": ref}
        return report(preds, outcomes, reference)["drift"]["features"]["primary_category"]

    assert drifted(40)["values"]["latest"] == pytest.approx(0.2)
    assert drifted(40)["drifted"] == {"previous": True, "latest": True}  # 0.2 itself is a review case
    assert drifted(41)["drifted"] == {"previous": False, "latest": False}  # 0.19


def test_too_few_unique_orders_in_a_window():
    preds, outcomes = labeled()
    cur = current(latest_n=99)
    result = report(preds, outcomes, reference_for(preds, outcomes, cur))
    latest = result["drift"]["windows"][1]
    assert latest["unique_orders"] == 99 and latest["sufficient"] is False
    assert result["drift"]["features"]["promise_days"]["values"]["latest"] is None
    assert result["sufficient"]["drift_windows"] is False


def test_retried_orders_do_not_inflate_window_counts():
    preds, outcomes = labeled()
    cur = current(60, 60)
    cur = pd.concat([cur, cur, cur], ignore_index=True)  # 540 rows, 120 unique orders
    result = report(preds, outcomes, reference_for(preds, outcomes, cur))
    assert [w["unique_orders"] for w in result["drift"]["windows"]] == [60, 60]
    assert result["sufficient"]["drift_windows"] is False


def test_persistence_needs_both_windows():
    preds, outcomes = labeled()
    one = report(preds, outcomes, reference_for(preds, outcomes, current(latest_drift=True)))
    assert one["drift"]["persistent"] == []
    assert one["drift"]["features"]["promise_days"]["drifted"] == {"previous": False, "latest": True}
    assert one["retrain_recommended"] is False

    both = report(
        preds, outcomes, reference_for(preds, outcomes, current(latest_drift=True, previous_drift=True))
    )
    assert "promise_days" in both["drift"]["persistent"] and "customer_state" in both["drift"]["persistent"]
    assert both["retrain_recommended"] is True
    reason = both["reasons"][0]
    assert reason.startswith("persistent drift: ") and "150 and 150 unique orders" in reason
    assert "200 unique mature orders, 40 late" in reason


def test_windows_do_not_overlap():
    result = report(*labeled(), reference_for(*labeled()))
    previous, latest = result["drift"]["windows"]
    assert previous["end"] == latest["start"]
    assert latest["end"] == AS_OF_DT.isoformat()


def test_predictions_are_deduplicated_per_order():
    preds, outcomes = labeled(duplicates=3)
    result = report(preds, outcomes, reference_for(preds, outcomes))
    assert result["labels"]["unique_mature_orders"] == 200 and result["labels"]["predicted_orders"] == 200


def test_latest_prediction_wins_and_old_predictions_expire():
    preds, outcomes = labeled(n=200, late=40, hits=20)
    ref = reference_for(preds, outcomes)
    rescored = preds.copy()
    rescored["as_of"] = AS_OF_DT - timedelta(days=1)
    rescored["risk_probability"] = 1 - rescored["risk_probability"]  # inverted ranking: recall collapses
    both = pd.concat([preds, rescored], ignore_index=True)
    assert report(both, outcomes, ref)["labels"]["metrics"]["recall_at_10"] < 0.5
    expired = both.assign(as_of=AS_OF_DT - timedelta(days=61))
    result = report(expired, outcomes, ref)
    assert result["labels"]["unique_mature_orders"] == 0


def test_outcomes_not_available_by_as_of_are_ignored():
    preds, outcomes = labeled()
    outcomes["available_at"] = AS_OF_DT - timedelta(days=1)
    outcomes.loc[:99, "available_at"] = AS_OF_DT + timedelta(days=1)
    result = report(preds, outcomes, reference_for(preds, outcomes))
    assert result["labels"]["unique_mature_orders"] == 100


@pytest.mark.parametrize(
    ("n", "late"), [(99, 20), (200, 0), (200, 200)], ids=["too_few", "no_positives", "one_class"]
)
def test_insufficient_labels_suppress_retraining(n, late):
    preds, outcomes = labeled(n=200, late=40)
    preds, outcomes = preds.iloc[:n], outcomes.iloc[:n].copy()
    outcomes["late_label"] = [1] * late + [0] * (n - late) if late in (0, n) else outcomes["late_label"]
    ref = reference_for(*labeled())
    ref["current"] = current(latest_drift=True, previous_drift=True)  # drift is persistent ...
    result = report(preds, outcomes, ref)
    assert result["drift"]["persistent"]  # ... yet nothing is recommended
    assert result["retrain_recommended"] is False and result["reasons"] == []
    assert result["sufficient"]["labels"] is False
    assert any("labels insufficient" in note and "suppressed" in note for note in result["notes"])


def test_reason_recall_below_random_review_baseline():
    preds, outcomes = labeled(hits=2)  # recall 2/40 = 0.05
    result = report(preds, outcomes, reference_for(preds, outcomes))
    assert result["retrain_recommended"] is True
    assert any(
        r.startswith("recall@10% 0.0500 is below the 0.10 random-review baseline")
        and "200 unique mature orders, 40 late, K=20" in r
        for r in result["reasons"]
    )


def test_reason_recall_below_80_percent_of_reference():
    preds, outcomes = labeled(hits=20)  # recall 0.5
    result = report(preds, outcomes, reference_for(preds, outcomes, recall_at_10=0.7))  # limit 0.56
    assert [r for r in result["reasons"] if "80% of the validation reference 0.7000" in r]
    ok = report(
        preds, outcomes, reference_for(preds, outcomes, recall_at_10=0.625)
    )  # limit 0.50: equal passes
    assert ok["retrain_recommended"] is False


def test_reason_average_precision_drop():
    preds, outcomes = labeled()
    ap = reference_for(preds, outcomes)["metrics"]["pr_auc"]
    result = report(preds, outcomes, reference_for(preds, outcomes, pr_auc=ap + 0.06))
    assert [r for r in result["reasons"] if r.startswith("average precision") and "0.0600 below" in r]
    assert not report(preds, outcomes, reference_for(preds, outcomes, pr_auc=ap + 0.05))["reasons"]


def test_reason_brier_rise():
    preds, outcomes = labeled()
    brier = reference_for(preds, outcomes)["metrics"]["brier"]
    result = report(preds, outcomes, reference_for(preds, outcomes, brier=brier - 0.03))
    assert [r for r in result["reasons"] if r.startswith("Brier") and "0.0300 above" in r]
    assert not report(preds, outcomes, reference_for(preds, outcomes, brier=brier - 0.02))["reasons"]


def test_reference_metrics_from_release():
    release = {"gate": {"candidate": {"recall_at_10": 0.4, "pr_auc": 0.3, "brier": 0.1, "n": 5}}}
    assert mon.reference_metrics(release) == {"recall_at_10": 0.4, "pr_auc": 0.3, "brier": 0.1}
    assert mon.reference_metrics({"approach": "x", "metrics": {"x": {"brier": 0.2}}}) == {"brier": 0.2}
    assert mon.reference_metrics({}) is None
