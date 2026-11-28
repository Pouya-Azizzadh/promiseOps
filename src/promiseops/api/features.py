"""Feature lookup for a single order."""

from datetime import datetime
from typing import Protocol

import pandas as pd


class FeatureProvider(Protocol):
    def __call__(self, conn, order_ids: list[str], as_of: datetime) -> pd.DataFrame: ...


def default_feature_provider(conn, order_ids: list[str], as_of: datetime) -> pd.DataFrame:
    from promiseops import data

    return data.build_features(conn, order_ids, as_of=as_of)


def feature_row(frame: pd.DataFrame, order_id: str) -> pd.DataFrame | None:
    """The single row for order_id (column or index shape), None if absent."""
    keys = frame["order_id"] if "order_id" in frame.columns else frame.index.to_series()
    rows = frame[(keys == order_id).to_numpy()]
    if len(rows) > 1:
        raise ValueError(f"multiple feature rows for order {order_id!r}")
    return rows if len(rows) == 1 else None
