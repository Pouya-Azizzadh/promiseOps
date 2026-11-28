"""Serving adapter over the shared model bundle (promiseops.bundle)."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from promiseops import bundle as shared

RELEASE_FILE = shared.RELEASE_FILE

_log = logging.getLogger("promiseops.api")


@dataclass(frozen=True)
class Bundle:
    model: Any
    model_version: str
    model_sha256: str
    feature_names: tuple[str, ...]

    def predict_risk(self, frame: pd.DataFrame) -> float:
        """Probability of the positive class for a one-row frame."""
        ordered = frame[list(self.feature_names)]
        proba = self.model.predict_proba(ordered)
        column = list(self.model.classes_).index(1)
        risk = float(np.clip(proba[0][column], 0.0, 1.0))
        if not np.isfinite(risk):
            raise ValueError("model returned a non-finite risk")
        return risk


class _Invalid(Exception):
    """Carries a fixed, safe reason; never built from exception text."""


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise _Invalid("release record has an invalid model identity")
    return value


def _features(value: Any) -> tuple[str, ...]:
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(n, str) and n for n in value)
        or len(set(value)) != len(value)
    ):
        raise _Invalid("release record has an invalid feature list")
    return tuple(value)


def load_bundle(release_dir: Path) -> Bundle | None:
    """Verify and load the bundle; log a fixed reason and return None on any problem."""
    try:
        try:
            model, release = shared.load_bundle(release_dir)
        except shared.BundleIntegrityError:
            raise _Invalid("bundle integrity check failed") from None
        except (FileNotFoundError, NotADirectoryError):
            raise _Invalid("bundle files missing") from None
        version = _text(release.get("model_version"))
        sha = _text(release.get("model_sha256"))
        names = _features(release.get("features"))
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise _Invalid("model lacks predict_proba or classes_")
        if 1 not in list(model.classes_):
            raise _Invalid("model has no positive class")
    except _Invalid as exc:
        _log.warning(str(exc), extra={"event": "bundle_invalid"})
        return None
    except Exception:  # noqa: BLE001 - the loader must never raise; the service reports 503 instead
        _log.warning("bundle load failed", extra={"event": "bundle_invalid"})
        return None
    _log.info("bundle loaded", extra={"model_version": version, "event": "bundle_loaded"})
    return Bundle(model=model, model_version=version, model_sha256=sha, feature_names=names)
