"""Constant-prevalence dummy model bundle for tests and local runs."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from promiseops import bundle as shared
from promiseops.data import FEATURE_COLUMNS


def write_dummy_bundle(
    release_dir: Path, *, prevalence: float = 0.1, feature_names: list[str] | None = None
) -> dict:
    """Write a bundle with the shared writer; model_version is derived from the model hash."""
    if not 0 < prevalence < 1:
        raise ValueError("prevalence must be in (0, 1)")
    feature_names = list(FEATURE_COLUMNS if feature_names is None else feature_names)
    n = 1000
    positives = round(prevalence * n)
    X = pd.DataFrame(0.0, index=range(n), columns=feature_names)
    y = [1] * positives + [0] * (n - positives)
    model = Pipeline([("model", DummyClassifier(strategy="prior"))]).fit(X, y)
    release = {
        "approach": "dummy_prior",
        "features": feature_names,
        "feature_contract_sha256": shared.feature_contract_sha256(),
    }
    return shared.save_bundle(release_dir, model, release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Write a dummy constant-prevalence model bundle.")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prevalence", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(write_dummy_bundle(args.out, prevalence=args.prevalence), indent=2))
