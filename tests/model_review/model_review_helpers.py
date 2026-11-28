"""Synthetic order builders for the model review tests."""

import os
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from promiseops.contracts import digest
from promiseops.data import ingest_batch

URL = os.environ.get("PROMISEOPS_TEST_DATABASE_URL")
ROOT = Path(__file__).resolve().parents[2]
STATES = ["SP", "RJ", "MG", "RS"]
CATS = ["books", "toys", "tools"]


def build(eng, specs):
    """specs: list of dict(order_id, approved_at(datetime utc), promised(date), delivered_at, out_avail, price)"""
    cust = [{"customer_id": f"c{s}", "customer_state": s} for s in STATES]
    sell = [{"seller_id": f"s{s}", "seller_state": s} for s in STATES]
    prods = [{"product_id": f"p{c}", "category": c, "weight_g": 100 + 50 * i} for i, c in enumerate(CATS)]
    orders, items, pays, outs = [], [], [], []
    for i, s in enumerate(specs):
        oid = s["order_id"]
        orders.append(
            {
                "order_id": oid,
                "customer_id": f"c{STATES[i % 4]}",
                "approved_at": s["approved_at"].isoformat(),
                "promised_date": s["promised"].isoformat(),
            }
        )
        items.append(
            {
                "order_id": oid,
                "item_id": 1,
                "product_id": f"p{CATS[i % 3]}",
                "seller_id": f"s{STATES[(i + 1) % 4]}",
                "price": s.get("price", 20 + i % 50),
                "freight": 5,
            }
        )
        pays.append(
            {
                "order_id": oid,
                "sequence": 1,
                "payment_type": "credit_card",
                "installments": 1 + i % 4,
                "value": 25 + i % 50,
            }
        )
        if s.get("delivered_at") is not None:
            outs.append(
                {
                    "order_id": oid,
                    "delivered_at": s["delivered_at"].isoformat(),
                    "available_at": s["out_avail"].isoformat(),
                }
            )
    last = max(datetime.fromisoformat(o["approved_at"]) for o in orders)
    ob = {
        "schema_version": "1.0",
        "batch_id": "ob-orders",
        "kind": "orders",
        "available_at": (last + timedelta(seconds=1)).isoformat(),
        "customers": cust,
        "sellers": sell,
        "products": prods,
        "orders": orders,
        "items": items,
        "payments": pays,
    }
    asof = "2030-01-01T00:00:00+00:00"
    ingest_batch(eng, ob, as_of=asof, expected_sha256=digest(ob))
    if outs:
        mx = max(datetime.fromisoformat(o["available_at"]) for o in outs)
        ub = {
            "schema_version": "1.0",
            "batch_id": "ob-outcomes",
            "kind": "outcomes",
            "available_at": mx.isoformat(),
            "outcomes": outs,
        }
        ingest_batch(eng, ub, as_of=asof, expected_sha256=digest(ub))


def synth(n=600, seed=7, start=datetime(2017, 1, 1, 12, tzinfo=UTC), days=180, late_rate=0.15):
    rnd = random.Random(seed)
    specs = []
    for i in range(n):
        ap = start + timedelta(seconds=int(rnd.random() * days * 86400))
        promise_days = rnd.randint(8, 25)
        promised = (ap + timedelta(days=promise_days)).date()
        # lateness depends mildly on short promise
        p = late_rate * (1.6 if promise_days < 12 else 0.8)
        late = rnd.random() < p
        deliver = datetime.combine(promised, datetime.min.time(), tzinfo=UTC) + timedelta(
            days=(rnd.randint(2, 6) if late else -rnd.randint(1, 5)), hours=15
        )
        if deliver <= ap:
            deliver = ap + timedelta(days=1)
        specs.append(
            {
                "order_id": f"ord{i:05d}",
                "approved_at": ap,
                "promised": promised,
                "delivered_at": deliver,
                "out_avail": deliver + timedelta(days=7),
                "price": rnd.randint(10, 300),
            }
        )
    return specs
