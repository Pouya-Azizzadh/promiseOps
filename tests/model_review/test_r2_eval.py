import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss

from promiseops import model as m
from promiseops.model import cohort_hash, compare_candidate, evaluate, gate_results


@pytest.mark.parametrize("n", [1, 2, 9, 10, 11, 19, 20, 21, 100, 101])
def test_k(n):
    rng = np.random.default_rng(n)
    y = np.zeros(n, int)
    if n == 1:
        with pytest.raises(m.InsufficientCohort):
            evaluate(["a"], [1], [0.5])  # single-class refused
        return
    y[: max(1, n // 3)] = 1
    rng.shuffle(y)
    ids = [f"o{i:04d}" for i in range(n)]
    r = evaluate(ids, y, rng.random(n))
    assert r["k"] == max(1, math.ceil(0.1 * n))


def test_k_n1_unreachable():
    # N=1 can never have both classes, so K=1 for N=1 is not reachable via evaluate();
    # the formula is still max(1, ceil(.1N)) for N>=2
    with pytest.raises(m.InsufficientCohort):
        evaluate(["a"], [0], [0.1])


def test_hand_computation_and_sklearn():
    ids = [f"o{i}" for i in range(20)]
    y = [1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    risk = [
        0.9,
        0.9,
        0.1,
        0.8,
        0.2,
        0.3,
        0.05,
        0.02,
        0.7,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.01,
        0.6,
        0.01,
        0.01,
        0.01,
        0.01,
    ]
    r = evaluate(ids, y, risk)
    # K=2; ranking: o0 (0.9), o1(0.9) tie -> ascending id (o0 before o1; "o0"<"o1") ; top2 = o0,o1 -> hits=1
    assert r["k"] == 2 and r["recall_at_10"] == 1 / 4 and r["precision_at_10"] == 1 / 2
    assert r["pr_auc"] == pytest.approx(average_precision_score(y, risk))
    assert r["brier"] == pytest.approx(brier_score_loss(y, risk))
    assert r["brier"] == pytest.approx(np.mean((np.array(risk) - np.array(y)) ** 2))
    # hand AP: sort by risk desc w/ ties group; sklearn handles ties by thresholds; just compare w/ sklearn
    assert r["prevalence"] == 0.2 and r["n"] == 20 and r["late"] == 4


def test_tie_order_by_ascending_id_independent_of_input_order():
    ids = ["b", "a", "c", "d", "e", "f", "g", "h", "i", "j"]
    y = [1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    risk = [0.5] * 10  # all tied; K=1 -> picks id "a" (y=0)
    r = evaluate(ids, y, risk)
    assert r["k"] == 1 and r["recall_at_10"] == 0.0
    # permutation of input yields the same
    p = np.random.default_rng(0).permutation(10)
    r2 = evaluate([ids[i] for i in p], [y[i] for i in p], [risk[i] for i in p])
    assert r == r2
    # put the positive at id "a": should hit
    ids2 = ["a" if x == "b" else ("b" if x == "a" else x) for x in ids]
    assert evaluate(ids2, y, risk)["recall_at_10"] == 0.5


def test_tie_order_is_string_not_numeric():
    # "o10" < "o2" lexicographically; contract says order ID (strings)
    ids = ["o2", "o10"] + [f"x{i}" for i in range(8)]
    y = [1, 0] + [0] * 7 + [1]
    r = evaluate(ids, y, [0.5, 0.5] + [0.1] * 8)
    assert r["k"] == 1 and r["recall_at_10"] == 0.0  # picks "o10"


def M(rec, pr, br):
    return {"recall_at_10": rec, "pr_auc": pr, "brier": br}


def test_gate_boundaries():
    ch = M(0.5, 0.30, 0.10)
    assert gate_results(M(0.5, 0.30, 0.10), ch) == {"recall_at_10": True, "pr_auc": True, "brier": True}
    assert not gate_results(M(0.5 - 1e-12, 0.30, 0.10), ch)["recall_at_10"]
    assert gate_results(M(0.5, 0.28, 0.10), ch)["pr_auc"]  # exactly -0.02
    assert not gate_results(M(0.5, 0.2799999, 0.10), ch)["pr_auc"]
    assert gate_results(M(0.5, 0.30, 0.105), ch)["brier"]  # exactly +0.005
    assert not gate_results(M(0.5, 0.30, 0.1050001), ch)["brier"]


def test_gate_float_boundary_cases():
    # M-S2: a value exactly 0.02 below (or 0.005 above) the champion passes the gate despite float error
    bad = []
    rng = np.random.default_rng(1)
    for _ in range(20000):
        c = round(float(rng.uniform(0.05, 0.9)), 4)
        cand_pr = round(c - 0.02, 4)  # exactly 0.02 lower in decimal
        if not gate_results(M(0.5, cand_pr, 0.1), M(0.5, c, 0.1))["pr_auc"]:
            bad.append(("pr", c, cand_pr))
        b = round(float(rng.uniform(0.01, 0.3)), 4)
        cand_b = round(b + 0.005, 4)
        if not gate_results(M(0.5, 0.3, cand_b), M(0.5, 0.3, b))["brier"]:
            bad.append(("brier", b, cand_b))
    assert not bad, bad[:5]


def frame(ids, y, p):
    return pd.DataFrame({"order_id": ids})


class Fixed:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        p = np.asarray([self.p[i] for i in X.index])
        return np.c_[1 - p, p]


def test_compare_identical_ids_and_hash_order_independent():
    from promiseops.data import FEATURE_COLUMNS

    n = 200
    rng = np.random.default_rng(3)
    ids = [f"o{i:04d}" for i in range(n)]
    df = pd.DataFrame(rng.random((n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    df.insert(0, "order_id", ids)
    df["late_label"] = (rng.random(n) < 0.2).astype(int)
    a = Fixed(dict(enumerate(rng.random(n))))
    b = Fixed(dict(enumerate(rng.random(n))))
    r1 = compare_candidate(a, b, df)
    shuf = df.sample(frac=1, random_state=1)
    r2 = compare_candidate(a, b, shuf)
    # Fixed indexes by df.index so each model sees the same rows regardless of order
    assert r1["cohort_hash"] == r2["cohort_hash"] == cohort_hash(ids)
    assert r1["candidate"]["n"] == r1["champion"]["n"] == n
    # metrics are order independent
    assert r1["candidate"]["pr_auc"] == pytest.approx(r2["candidate"]["pr_auc"])
    assert r1["candidate"]["recall_at_10"] == r2["candidate"]["recall_at_10"]
    assert cohort_hash(ids) != cohort_hash(ids[:-1])
    # delimiter-ambiguity check
    assert cohort_hash(["a\nb"]) == cohort_hash(
        ["a", "b"]
    )  # known: "\n" join is ambiguous (ids can't contain \n per SAFE_ID)
