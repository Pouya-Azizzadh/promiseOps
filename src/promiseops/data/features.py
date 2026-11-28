"""Shared training/serving features, built from the committed tables as of a cutoff.

Release rule (S1): an order is available for prediction once `approved_at <= as_of` (predict at approval).
A batch's `available_at` only orders ingestion and replay; it never hides an already approved order.
Labels (`labeled=True`) additionally need `outcomes.available_at <= as_of`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import pandas as pd
from sqlalchemy import Connection, Engine, bindparam, text

from ..contracts import instant
from .queries import FEATURES

FEATURE_COLUMNS = [
    "item_count",
    "seller_count",
    "total_price",
    "total_freight",
    "total_weight_g",
    "payment_total",
    "max_installments",
    "promise_days",
    "approval_hour",
    "approval_weekday",
    "interstate_fraction",
    "customer_state",
    "primary_seller_state",
    "primary_category",
    "primary_payment_type",
]

# PostgreSQL allows 65,535 bind parameters per statement; stay far below it.
ID_CHUNK = 20_000

_QUERY = text(FEATURES).bindparams(bindparam("ids", expanding=True))


@contextmanager
def _connected(connection: Engine | Connection) -> Iterator[Connection]:
    """Yield a connection: an Engine gets its own (closed afterwards), a Connection is used as is."""
    if isinstance(connection, Engine):
        with connection.connect() as own:
            yield own
    else:
        yield connection


def build_features(
    connection: Engine | Connection,
    order_ids: Iterable[str],
    *,
    as_of: str,
    labeled: bool = False,
) -> pd.DataFrame:
    """Return the 15 shared features, one row per known order, in first-occurrence order of `order_ids`.

    Items and payments are aggregated separately (no join fan-out). With `labeled=True` the frame also has
    `late_label` and only holds orders whose outcome is available by `as_of`. Any number of ids is accepted.
    """
    cutoff = instant(as_of)
    ids = list(dict.fromkeys(order_ids))
    columns = ["order_id", *FEATURE_COLUMNS, *(["late_label"] if labeled else [])]
    if not ids:
        return pd.DataFrame(columns=columns)

    records = []
    with _connected(connection) as db:
        for start in range(0, len(ids), ID_CHUNK):
            params = {"ids": ids[start : start + ID_CHUNK], "cutoff": cutoff, "labeled": labeled}
            records.extend(dict(row) for row in db.execute(_QUERY, params).mappings())

    frame = pd.DataFrame(records)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    if not labeled:
        frame = frame.drop(columns=["late_label"])

    found = set(frame["order_id"])
    ordered = [order_id for order_id in ids if order_id in found]
    frame = frame.set_index("order_id").reindex(ordered).reset_index()
    return frame[columns].reset_index(drop=True)
