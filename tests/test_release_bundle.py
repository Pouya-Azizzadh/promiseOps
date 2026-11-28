"""The bundle under release/ is what the app image serves and the worker treats as incumbent: it must verify and score."""

from pathlib import Path

import numpy as np
import pandas as pd

from promiseops import bundle
from promiseops.api.bundle import load_bundle
from promiseops.data import FEATURE_COLUMNS

RELEASE = Path(__file__).resolve().parents[1] / "release"
CATEGORICAL = {"customer_state", "primary_seller_state", "primary_category", "primary_payment_type"}


def test_release_holds_exactly_the_bundle_files():
    assert sorted(p.name for p in RELEASE.iterdir()) == [bundle.MODEL_FILE, bundle.RELEASE_FILE]


def test_release_verifies_before_unpickling_and_was_accepted():
    release = bundle.verify_bundle(RELEASE)
    assert release["gate"]["decision"] == "accept"
    assert release["model_version"].endswith(release["model_sha256"][:12])


def test_api_adapter_loads_it_and_scores_one_order():
    loaded = load_bundle(RELEASE)
    assert loaded is not None and tuple(loaded.feature_names) == tuple(FEATURE_COLUMNS)
    row = {
        name: ("SP" if name.endswith("_state") else "unknown") if name in CATEGORICAL else 1.0
        for name in FEATURE_COLUMNS
    }
    row["primary_payment_type"] = "credit_card"
    risk = loaded.predict_risk(pd.DataFrame([row]))
    assert 0.0 <= risk <= 1.0 and np.isfinite(risk)
