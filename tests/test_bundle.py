"""Tests for the immutable model bundle and its release record."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from promiseops import bundle as b
from promiseops import model as m
from promiseops.data import FEATURE_COLUMNS

CUTOFFS = {
    "train_start": "2017-01-01T03:00:00+00:00",
    "train_end": "2018-02-01T02:59:59+00:00",
    "validation_end": "2018-05-01T02:59:59+00:00",
    "as_of": "2018-06-30T02:59:59+00:00",
    "mature_cutoff": "2018-01-02T02:59:59+00:00",
}
REQUIRED_FIELDS = {
    "model_sha256",
    "model_version",
    "source_commit",
    "software",
    "dataset",
    "feature_contract_sha256",
    "cutoffs",
    "label_cutoff",
    "train",
    "validation",
    "metrics",
    "gate",
}


def frame(n, seed):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(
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
            "customer_state": rng.choice(["SP", "RJ", "BA"], n),
            "primary_seller_state": rng.choice(["SP", "MG"], n),
            "primary_category": rng.choice(["a", "b", "unknown"], n),
            "primary_payment_type": rng.choice(["credit_card", "boleto"], n),
        }
    )
    logit = -2.5 + 1.5 * (data["customer_state"] == "BA") - 0.03 * data["promise_days"]
    data["late_label"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return data


@pytest.fixture(scope="module")
def trained():
    train, validation = frame(2_000, seed=10), frame(800, seed=11)
    X, y = train[FEATURE_COLUMNS], train["late_label"]
    model = m.make_logistic().fit(X, y)
    baseline = m.make_baseline().fit(X, y)
    result = {
        "approach": "logistic_regression",
        "cutoffs": CUTOFFS,
        "maturity_days": 30,
        "train": m.cohort_summary(train),
        "validation": m.cohort_summary(validation),
        "metrics": {
            "baseline": m.evaluate(
                validation["order_id"], validation["late_label"], m.score(baseline, validation)
            ),
            "logistic_regression": m.evaluate(
                validation["order_id"], validation["late_label"], m.score(model, validation)
            ),
        },
    }
    decision = m.compare_candidate(model, baseline, validation)
    release = b.build_release(
        result,
        decision,
        source_commit="0" * 40,
        dataset=b.dataset_identity_from_receipts([("orders-20180101", "a" * 64)]),
        champion_version="baseline",
    )
    return model, validation, release


def test_bundle_round_trip_preserves_predictions(tmp_path, trained):
    model, validation, release = trained
    saved = b.save_bundle(tmp_path, model, release)
    loaded, loaded_release = b.load_bundle(tmp_path)

    np.testing.assert_array_equal(
        model.predict_proba(validation[FEATURE_COLUMNS]),
        loaded.predict_proba(validation[FEATURE_COLUMNS]),
    )
    assert loaded_release == saved
    assert saved["model_sha256"] == b.file_sha256(tmp_path / b.MODEL_FILE)
    assert saved["model_version"] == f"logistic_regression-{saved['model_sha256'][:12]}"


def test_release_record_contains_contract_fields(tmp_path, trained):
    model, _, release = trained
    saved = b.save_bundle(tmp_path, model, release)
    on_disk = json.loads((tmp_path / b.RELEASE_FILE).read_text())

    assert REQUIRED_FIELDS <= set(on_disk)
    assert on_disk == saved
    assert on_disk["features"] == list(FEATURE_COLUMNS)
    assert on_disk["label_cutoff"] == {"train": CUTOFFS["train_end"], "evaluation": CUTOFFS["as_of"]}
    assert on_disk["gate"]["decision"] in {"accept", "reject"}
    assert on_disk["gate"]["cohort_hash"] == on_disk["validation"]["cohort_hash"]
    assert on_disk["software"]["scikit-learn"]


def test_tampered_model_is_refused_before_unpickling(tmp_path, trained):
    model, _, release = trained
    b.save_bundle(tmp_path, model, release)
    with open(tmp_path / b.MODEL_FILE, "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(b.BundleIntegrityError):
        b.load_bundle(tmp_path)


def test_bundle_for_another_feature_contract_is_refused(tmp_path, trained):
    model, _, release = trained
    b.save_bundle(tmp_path, model, release)
    path = tmp_path / b.RELEASE_FILE
    record = json.loads(path.read_text())
    record["feature_contract_sha256"] = "f" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(b.BundleIntegrityError):
        b.verify_bundle(tmp_path)


def test_save_leaves_no_temporary_files(tmp_path, trained):
    model, _, release = trained
    b.save_bundle(tmp_path, model, release)
    assert sorted(p.name for p in tmp_path.iterdir()) == [b.MODEL_FILE, b.RELEASE_FILE]


def test_dataset_identity_is_order_independent_and_content_sensitive():
    receipts = [("orders-20180101", "a" * 64), ("outcomes-20180101", "b" * 64)]
    same = b.dataset_identity_from_receipts(receipts)
    assert same == b.dataset_identity_from_receipts(list(reversed(receipts)))
    assert same["batches"] == 2
    changed = b.dataset_identity_from_receipts([receipts[0], ("outcomes-20180101", "c" * 64)])
    assert changed["receipts_sha256"] != same["receipts_sha256"]
