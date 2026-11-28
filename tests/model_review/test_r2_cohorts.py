from datetime import timedelta

import pytest
from model_review_helpers import URL, build

from promiseops import model as m
from promiseops.model import resolve_cutoffs

pytestmark = pytest.mark.skipif(
    not URL, reason="Set PROMISEOPS_TEST_DATABASE_URL for PostgreSQL review tests"
)


TE, VE, AS = "2017-04-30T23:59:59-03:00", "2017-05-31T23:59:59-03:00", "2017-07-31T23:59:59-03:00"
C = resolve_cutoffs(TE, VE, AS)


def mk(oid, ap, out_av, promised=None):
    return {
        "order_id": oid,
        "approved_at": ap,
        "promised": promised or (ap + timedelta(days=15)).date(),
        "delivered_at": out_av - timedelta(days=1),
        "out_avail": out_av,
    }


def test_cohort_edges(engine):
    te, mc, ve, ao = C["train_end"], C["mature_cutoff"], C["validation_end"], C["as_of"]
    ts = C["train_start"]
    specs = [
        mk("t_ok", mc - timedelta(days=5), te - timedelta(days=1)),
        mk("t_label_te_plus_1s", mc - timedelta(days=5), te + timedelta(seconds=1)),
        mk("t_label_exact_te", mc - timedelta(days=5), te),
        mk("t_approved_at_mature_cutoff", mc, te - timedelta(days=1)),
        mk("t_approved_mc_plus_1s", mc + timedelta(seconds=1), te - timedelta(days=1)),
        mk(
            "t_approved_at_train_end", te, te + timedelta(days=3)
        ),  # approved exactly train_end -> train? val?
        mk("t_approved_at_train_start", ts, te - timedelta(days=1)),
        mk("t_before_train_start", ts - timedelta(seconds=1), te - timedelta(days=1)),
        mk("v_ok", te + timedelta(seconds=1), ao - timedelta(days=1)),
        mk("v_label_after_asof", te + timedelta(days=2), ao + timedelta(seconds=1)),
        mk("v_label_exact_asof", te + timedelta(days=2), ao),
        mk("v_approved_at_val_end", ve, ao - timedelta(days=1)),
        mk("v_approved_after_val_end", ve + timedelta(seconds=1), ao - timedelta(days=1)),
    ]
    # order approved must be <= batch.available_at; build uses last approved +1s; outcome avail may exceed asof of ingest? uses 2030
    build(engine, specs)
    tr = m._query_ids(engine, m._TRAIN_IDS, {k: C[k] for k in ("train_start", "mature_cutoff", "train_end")})
    va = m._query_ids(engine, m._VALIDATION_IDS, {k: C[k] for k in ("train_end", "validation_end", "as_of")})
    assert "t_ok" in tr
    assert "t_label_te_plus_1s" not in tr  # label 1s after train_end excluded
    assert "t_label_exact_te" in tr  # <= train_end included
    assert "t_approved_at_mature_cutoff" in tr  # inclusive
    assert "t_approved_mc_plus_1s" not in tr
    assert (
        "t_approved_at_train_end" not in tr and "t_approved_at_train_end" not in va
    )  # in the 30d gap and not in validation (> train_end strict)
    assert "t_approved_at_train_start" in tr
    assert "t_before_train_start" not in tr
    assert "v_ok" in va and "v_label_after_asof" not in va and "v_label_exact_asof" in va
    assert "v_approved_at_val_end" in va and "v_approved_after_val_end" not in va
    # train/validation disjoint
    assert not set(tr) & set(va)
    # train-label vs as_of: label_te_plus_1s order has a label by as_of but is not in train cohort
    # validation excludes orders approved <= train_end even when labelled
    assert "t_label_te_plus_1s" not in va


def test_load_cohort_label_as_of(engine):
    """load_cohort with as_of=train_end hides labels that arrive later; with as_of they'd be present."""
    te, mc = C["train_end"], C["mature_cutoff"]
    specs = [mk("a", mc - timedelta(days=5), te + timedelta(seconds=1))]
    build(engine, specs)
    f_te = m.load_cohort(engine, ["a"], as_of=te)
    f_as = m.load_cohort(engine, ["a"], as_of=C["as_of"])
    assert len(f_te) == 0 and len(f_as) == 1


def test_train_uses_train_end_for_train_labels(engine, monkeypatch):
    from model_review_helpers import synth

    build(engine, synth(1200))
    calls = []
    orig = m.load_cohort

    def spy(conn, ids, *, as_of):
        calls.append((len(ids), as_of))
        return orig(conn, ids, as_of=as_of)

    monkeypatch.setattr(m, "load_cohort", spy)
    res = m.train_candidate(engine, train_end=TE, validation_end=VE, as_of=AS)
    assert calls[0][1] == C["train_end"] and calls[1][1] == C["as_of"]
    assert res["train"]["n"] >= 100
