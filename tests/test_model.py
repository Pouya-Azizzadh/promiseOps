"""Behavioural tests for candidate training, evaluation and gates.

Unit tests run everywhere (including CI). Integration tests need PostgreSQL and run
only when PROMISEOPS_TEST_DATABASE_URL is set; they use an isolated schema that is
dropped afterwards.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from promiseops import model as m
from promiseops.data import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def synthetic_frame(n, seed):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "order_id": [f"o{seed}-{i:05d}" for i in range(n)],
            "item_count": rng.integers(1, 4, n),
            "seller_count": rng.integers(1, 3, n),
            "total_price": rng.lognormal(4.4, 1.0, n),
            "total_freight": rng.lognormal(2.8, 0.6, n),
            "total_weight_g": rng.lognormal(6.6, 1.2, n),
            "payment_total": rng.lognormal(4.6, 1.0, n),
            "max_installments": rng.integers(1, 11, n),
            "promise_days": rng.integers(1, 60, n),
            "approval_hour": rng.integers(0, 24, n),
            "approval_weekday": rng.integers(0, 7, n),
            "interstate_fraction": rng.integers(0, 2, n).astype(float),
            "customer_state": rng.choice(["SP", "RJ", "MG", "BA"], n),
            "primary_seller_state": rng.choice(["SP", "MG", "PR"], n),
            "primary_category": rng.choice(["a", "b", "c", "unknown"], n),
            "primary_payment_type": rng.choice(["credit_card", "boleto"], n),
        }
    )
    logit = -2.5 + 1.5 * (frame["customer_state"] == "BA") - 0.03 * frame["promise_days"]
    frame["late_label"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame


class ConstantModel:
    """Minimal stand-in exposing predict_proba."""

    def __init__(self, risk):
        self.risk = np.asarray(risk, dtype=float)

    def predict_proba(self, X):
        risk = np.resize(self.risk, len(X))
        return np.column_stack([1 - risk, risk])


METRICS = {"recall_at_10": 0.5, "pr_auc": 0.30, "brier": 0.10}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n, expected_k", [(2, 1), (10, 1), (11, 2), (30, 3), (31, 4), (20241, 2025)])
def test_top_k_is_integer_ceiling_of_ten_percent(n, expected_k):
    labels = [1] + [0] * (n - 1)
    result = m.evaluate([f"{i:06d}" for i in range(n)], labels, np.zeros(n))
    assert result["k"] == expected_k


def test_ties_are_broken_by_ascending_order_id():
    ids = ["b", "a", "c", "d", "e", "f", "g", "h", "i", "j"]
    labels = [0, 1, 0, 0, 0, 0, 0, 0, 0, 1]
    result = m.evaluate(ids, labels, np.full(10, 0.5))
    # K = 1 and every risk is equal, so only "a" (smallest ID) is selected.
    assert result["k"] == 1
    assert result["recall_at_10"] == pytest.approx(0.5)
    assert result["precision_at_10"] == pytest.approx(1.0)


def test_metrics_match_hand_computation():
    ids = [f"o{i}" for i in range(10)]
    labels = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    risk = [0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2]
    result = m.evaluate(ids, labels, risk)
    assert result["n"] == 10 and result["late"] == 2 and result["prevalence"] == pytest.approx(0.2)
    assert result["recall_at_10"] == pytest.approx(0.5)
    assert result["precision_at_10"] == pytest.approx(1.0)
    expected_brier = np.mean((np.array(risk) - np.array(labels)) ** 2)
    assert result["brier"] == pytest.approx(expected_brier)
    # Ranking: positive, negative, positive -> AP = (1/1 + 2/3) / 2
    assert result["pr_auc"] == pytest.approx((1 + 2 / 3) / 2)


@pytest.mark.parametrize("labels", [[0] * 200, [1] * 200])
def test_single_class_cohort_is_reported_not_scored(labels):
    with pytest.raises(m.InsufficientCohort):
        m.evaluate([f"{i}" for i in range(200)], labels, np.full(200, 0.1))


def test_small_cohort_is_insufficient():
    frame = synthetic_frame(m.MIN_COHORT - 1, seed=1)
    frame.loc[0, "late_label"] = 1
    frame.loc[1, "late_label"] = 0
    with pytest.raises(m.InsufficientCohort):
        m.check_cohort(frame, "train")


# ---------------------------------------------------------------------------
# Cutoffs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "train_end, validation_end, as_of",
    [
        ("2018-02-01T00:00:00+00:00", "2018-01-01T00:00:00+00:00", "2018-06-01T00:00:00+00:00"),
        ("2018-01-01T00:00:00+00:00", "2018-02-01T00:00:00+00:00", "2018-01-15T00:00:00+00:00"),
        ("2018-01-01T00:00:00+00:00", "2018-01-01T00:00:00+00:00", "2018-06-01T00:00:00+00:00"),
    ],
)
def test_cutoffs_must_be_strictly_ordered(train_end, validation_end, as_of):
    with pytest.raises(ValueError):
        m.resolve_cutoffs(train_end, validation_end, as_of)


def test_naive_timestamps_are_rejected():
    with pytest.raises(ValueError):
        m.resolve_cutoffs("2018-01-31T23:59:59", "2018-04-30T23:59:59-03:00", "2018-06-29T23:59:59-03:00")


def test_maturity_cutoff_is_train_end_minus_window():
    cutoffs = m.resolve_cutoffs(
        "2018-01-31T23:59:59-03:00",
        "2018-04-30T23:59:59-03:00",
        "2018-06-29T23:59:59-03:00",
        maturity_days=30,
    )
    assert (cutoffs["train_end"] - cutoffs["mature_cutoff"]).days == 30
    assert cutoffs["train_end"].utcoffset().total_seconds() == 0


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("factory", [m.make_logistic, m.make_hgb])
def test_pipelines_score_unseen_categories_and_missing_values(factory):
    train = synthetic_frame(2_000, seed=2)
    fitted = factory().fit(train[FEATURE_COLUMNS], train["late_label"])

    serving = synthetic_frame(50, seed=3)
    serving.loc[0, "customer_state"] = "ZZ"
    serving.loc[1, "primary_category"] = "category_never_seen"
    serving.loc[2, "total_price"] = np.nan
    serving.loc[3, "primary_payment_type"] = None
    serving.loc[4, "promise_days"] = 400  # outside the training range

    risk = fitted.predict_proba(serving[FEATURE_COLUMNS])[:, 1]
    assert np.isfinite(risk).all()
    assert ((risk >= 0) & (risk <= 1)).all()


@pytest.mark.parametrize("factory", [m.make_logistic, m.make_hgb])
def test_training_is_deterministic(factory):
    train = synthetic_frame(2_000, seed=4)
    first = factory().fit(train[FEATURE_COLUMNS], train["late_label"])
    second = factory().fit(train[FEATURE_COLUMNS], train["late_label"])
    np.testing.assert_array_equal(
        first.predict_proba(train[FEATURE_COLUMNS]),
        second.predict_proba(train[FEATURE_COLUMNS]),
    )


def test_baseline_predicts_training_prevalence():
    train = synthetic_frame(1_000, seed=5)
    baseline = m.make_baseline().fit(train[FEATURE_COLUMNS], train["late_label"])
    risk = baseline.predict_proba(train[FEATURE_COLUMNS])[:, 1]
    assert np.allclose(risk, train["late_label"].mean())


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change, accepted",
    [
        ({}, True),
        ({"recall_at_10": 0.4999}, False),
        ({"pr_auc": 0.30 - 0.0199}, True),
        ({"pr_auc": 0.30 - 0.0201}, False),
        ({"brier": 0.10 + 0.0049}, True),
        ({"brier": 0.10 + 0.0051}, False),
    ],
)
def test_public_gates(change, accepted):
    candidate = {**METRICS, **change}
    assert all(m.gate_results(candidate, METRICS).values()) is accepted


def test_compare_candidate_scores_both_models_on_the_same_cohort():
    cohort = synthetic_frame(500, seed=6)
    good = ConstantModel(np.where(cohort["late_label"] == 1, 0.9, 0.1))
    constant = ConstantModel([cohort["late_label"].mean()])

    accepted = m.compare_candidate(good, constant, cohort)
    assert accepted["decision"] == "accept"
    assert accepted["candidate"]["n"] == accepted["champion"]["n"] == len(cohort)
    assert accepted["cohort_hash"] == m.cohort_hash(cohort["order_id"].tolist())

    rejected = m.compare_candidate(constant, good, cohort)
    assert rejected["decision"] == "reject"
    assert rejected["gates"]["recall_at_10"] is False


def test_cohort_hash_ignores_row_order():
    assert m.cohort_hash(["b", "a", "c"]) == m.cohort_hash(["c", "b", "a"])
    assert m.cohort_hash(["a", "b"]) != m.cohort_hash(["a", "b", "c"])


# ---------------------------------------------------------------------------
# PostgreSQL integration: cohort cutoffs on the supplied synthetic fixtures
# ---------------------------------------------------------------------------

DATABASE_URL = os.environ.get("PROMISEOPS_TEST_DATABASE_URL")
needs_db = pytest.mark.skipif(
    not DATABASE_URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL tests"
)

TRAIN_END = "2017-02-28T23:59:59-03:00"
VALIDATION_END = "2017-04-10T23:59:59-03:00"
AS_OF = "2017-04-15T23:59:59-03:00"
MATURITY_DAYS = 7


def _fixture(name):
    return json.loads((ROOT / "fixtures" / name).read_text())


@pytest.fixture(scope="module")
def fixture_db():
    from sqlalchemy import create_engine, text

    from promiseops.contracts import digest
    from promiseops.data import ingest_batch

    schema = f"test_model_{uuid.uuid4().hex[:8]}"
    admin = create_engine(DATABASE_URL)
    with admin.begin() as conn:
        conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_engine(DATABASE_URL, connect_args={"options": f"-csearch_path={schema}"})
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql((ROOT / "sql" / "001_initial_schema.sql").read_text())
        for name in ("synthetic-orders.json", "synthetic-outcomes.json"):
            payload = _fixture(name)
            ingest_batch(engine, payload, as_of=payload["available_at"], expected_sha256=digest(payload))
        yield engine
    finally:
        engine.dispose()
        with admin.begin() as conn:
            conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()


def _expected_cohorts():
    orders = pd.DataFrame(_fixture("synthetic-orders.json")["orders"])
    outcomes = pd.DataFrame(_fixture("synthetic-outcomes.json")["outcomes"])
    rows = orders.merge(outcomes, on="order_id")
    for column in ("approved_at", "available_at"):
        rows[column] = pd.to_datetime(rows[column], utc=True)
    cut = m.resolve_cutoffs(TRAIN_END, VALIDATION_END, AS_OF, maturity_days=MATURITY_DAYS)
    train = rows[
        (rows["approved_at"] >= cut["train_start"])
        & (rows["approved_at"] <= cut["mature_cutoff"])
        & (rows["available_at"] <= cut["train_end"])
    ]
    validation = rows[
        (rows["approved_at"] > cut["train_end"])
        & (rows["approved_at"] <= cut["validation_end"])
        & (rows["available_at"] <= cut["as_of"])
    ]
    excluded = {
        "label_after_train_end": rows[
            (rows["approved_at"] <= cut["mature_cutoff"]) & (rows["available_at"] > cut["train_end"])
        ],
        "inside_maturity_window": rows[
            (rows["approved_at"] > cut["mature_cutoff"]) & (rows["approved_at"] <= cut["train_end"])
        ],
        "label_after_as_of": rows[
            (rows["approved_at"] > cut["train_end"])
            & (rows["approved_at"] <= cut["validation_end"])
            & (rows["available_at"] > cut["as_of"])
        ],
    }
    return set(train["order_id"]), set(validation["order_id"]), excluded


@needs_db
def test_cohorts_follow_label_and_maturity_cutoffs(fixture_db):
    expected_train, expected_validation, excluded = _expected_cohorts()
    # The fixture must exercise every exclusion rule, otherwise this test proves nothing.
    assert all(len(frame) > 0 for frame in excluded.values())

    result = m.train_candidate(
        fixture_db,
        train_end=TRAIN_END,
        validation_end=VALIDATION_END,
        as_of=AS_OF,
        maturity_days=MATURITY_DAYS,
    )

    assert result["train"]["cohort_hash"] == m.cohort_hash(sorted(expected_train))
    assert result["validation"]["cohort_hash"] == m.cohort_hash(sorted(expected_validation))
    validation_ids = set(result["validation_cohort"]["order_id"])
    assert validation_ids == expected_validation
    assert not validation_ids & expected_train
    for frame in excluded.values():
        assert not set(frame["order_id"]) & (expected_train | validation_ids)


@needs_db
def test_train_candidate_reports_contract_metrics(fixture_db):
    result = m.train_candidate(
        fixture_db,
        train_end=TRAIN_END,
        validation_end=VALIDATION_END,
        as_of=AS_OF,
        maturity_days=MATURITY_DAYS,
    )
    assert set(result["metrics"]) == {"baseline", *m.APPROACHES}
    assert result["approach"] in m.APPROACHES
    for metrics in result["metrics"].values():
        assert metrics["n"] == result["validation"]["n"]
        assert 0 <= metrics["recall_at_10"] <= 1 and 0 <= metrics["brier"] <= 1
    decision = m.compare_candidate(result["model"], result["baseline"], result["validation_cohort"])
    assert decision["decision"] in {"accept", "reject"}
    assert decision["cohort_hash"] == result["validation"]["cohort_hash"]


@needs_db
def test_insufficient_training_cohort_is_reported(fixture_db):
    with pytest.raises(m.InsufficientCohort):
        m.train_candidate(
            fixture_db,
            train_end="2017-01-20T23:59:59-03:00",
            validation_end=VALIDATION_END,
            as_of=AS_OF,
            maturity_days=MATURITY_DAYS,
        )


@pytest.mark.parametrize(
    ("candidate", "champion", "gate", "passes"),
    [
        (0.28, 0.30, "pr_auc", True),  # exactly 0.02 lower
        (0.2799, 0.30, "pr_auc", False),
        (0.305, 0.30, "brier", True),  # exactly 0.005 higher
        (0.3051, 0.30, "brier", False),
        (0.5, 0.5, "recall_at_10", True),
        (0.4999, 0.5, "recall_at_10", False),
    ],
)
def test_gate_thresholds_are_exact_at_the_boundary(candidate, champion, gate, passes):
    cand, champ = dict(METRICS), dict(METRICS)
    cand[gate], champ[gate] = candidate, champion
    assert m.gate_results(cand, champ)[gate] is passes
