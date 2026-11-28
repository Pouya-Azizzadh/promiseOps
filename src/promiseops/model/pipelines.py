"""Feature groups and the three pipelines (baseline, logistic regression, gradient boosting).

All preprocessing lives inside the Pipeline, so serving applies exactly what training fitted.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    SplineTransformer,
    StandardScaler,
)

from ..data import FEATURE_COLUMNS

# Feature groups (decisions #6, #7, #8).
CATEGORICAL = ["customer_state", "primary_seller_state", "primary_category", "primary_payment_type"]
NUMERIC = [name for name in FEATURE_COLUMNS if name not in CATEGORICAL]
SKEWED = ["total_price", "total_freight", "total_weight_g", "payment_total"]
SPLINE = ["promise_days"]
OTHER_NUMERIC = [name for name in NUMERIC if name not in SKEWED + SPLINE]

RANDOM_STATE = 42


def make_baseline():
    """Constant training prevalence, the reference for the first candidate."""
    return DummyClassifier(strategy="prior")


def make_logistic():
    preprocess = ColumnTransformer(
        [
            (
                "skewed",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                    StandardScaler(),
                ),
                SKEWED,
            ),
            (
                "promise",
                make_pipeline(
                    SimpleImputer(strategy="median"),
                    SplineTransformer(n_knots=6, degree=3),
                ),
                SPLINE,
            ),
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), OTHER_NUMERIC),
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50),
                ),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocess),
            ("model", LogisticRegression(C=1.0, max_iter=2_000)),
        ]
    )


def make_hgb():
    preprocess = ColumnTransformer(
        [
            (
                "categorical",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                        encoded_missing_value=-1,
                        min_frequency=50,
                    ),
                ),
                CATEGORICAL,
            ),
            ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ]
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=50,
        l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))),
        early_stopping=False,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


APPROACHES = {
    "logistic_regression": make_logistic,
    "hist_gradient_boosting": make_hgb,
}
