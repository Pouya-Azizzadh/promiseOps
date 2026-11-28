"""Experiment: how should validation and test be split?  (read-only, no production change)

Train is ALWAYS the same temporal cohort used by the team (same SQL rules as model/cohorts.py).
Three ways to build validation/test from the later period are compared on the SAME fitted models:

  A  current          chronological: val = Feb-Apr 2018, test = May-Jun 2018
  B  week-blocks      pool Feb-Jun 2018, whole weeks alternate val/test (interleaved, deterministic)
  C  order-level      pool Feb-Jun 2018, each order assigned by hash(order_id)  (lead's literal reading)

Nothing here touches the database except SELECT, and nothing is registered in MLflow.

Run (from the repo root, venv active, .env exported):
    python experiments/val_test_split_experiment.py
Outputs go to artifacts/val_test_experiment/.
"""

from __future__ import annotations

import hashlib
import os
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from promiseops.data import FEATURE_COLUMNS
from promiseops.model.cohorts import InsufficientCohort
from promiseops.model.metrics import evaluate, score
from promiseops.model.pipelines import APPROACHES, CATEGORICAL, NUMERIC, make_baseline, make_hgb

TZ = "America/Sao_Paulo"


# The team passes cutoffs with a FIXED -03:00 offset (see release.json). During Brazilian summer time
# (until 2018-02-17) local clocks are at -02:00, so "2018-01-31T23:59:59-03:00" is 00:59:59 local on 1 Feb.
# Use the same instants as the worker so the cohorts match it exactly.
def _t(s):
    return pd.Timestamp(s).tz_convert(TZ)


TRAIN_START = _t("2017-01-01T00:00:00-03:00")
TRAIN_END = _t("2018-01-31T23:59:59-03:00")
MATURITY_DAYS = 30
VAL_END_A = _t("2018-04-30T23:59:59-03:00")
TEST_END_A = _t("2018-06-30T23:59:59-03:00")
ASOF_VAL_A = _t("2018-06-29T23:59:59-03:00")  # team's validation as_of
ASOF_TEST_A = _t("2018-08-29T23:59:59-03:00")  # team's test as_of; also used for the pool
OUT = Path("artifacts/val_test_experiment")
N_BOOT = 300
SEED = 42


# ----------------------------------------------------------------------------- loading
def load_frame() -> pd.DataFrame:
    """features_all.pkl (features + label + approved_at) joined with outcomes.available_at."""
    from sqlalchemy import create_engine, text

    frame = pd.read_pickle("data/features_all.pkl")
    engine = create_engine(os.environ["PROMISEOPS_DATABASE_URL"])
    with engine.connect() as conn:
        avail = pd.read_sql(text("SELECT order_id, available_at FROM outcomes"), conn)
    avail["available_at"] = pd.to_datetime(avail["available_at"], utc=True).dt.tz_convert(TZ)
    out = frame.merge(avail, on="order_id", how="inner", validate="one_to_one")
    if len(out) != len(frame):
        sys.exit(f"order mismatch between pickle ({len(frame)}) and outcomes ({len(out)})")
    out["approved_at"] = pd.to_datetime(out["approved_at"], utc=True).dt.tz_convert(TZ)
    return out


# ----------------------------------------------------------------------------- cohorts
def train_cohort(df: pd.DataFrame) -> pd.DataFrame:
    mature_cutoff = TRAIN_END - timedelta(days=MATURITY_DAYS)
    m = (df.approved_at >= TRAIN_START) & (df.approved_at <= mature_cutoff) & (df.available_at <= TRAIN_END)
    return df[m]


def split_a(df):
    val = df[(df.approved_at > TRAIN_END) & (df.approved_at <= VAL_END_A) & (df.available_at <= ASOF_VAL_A)]
    test = df[
        (df.approved_at > VAL_END_A) & (df.approved_at <= TEST_END_A) & (df.available_at <= ASOF_TEST_A)
    ]
    return val, test


def pool_cohort(df):
    return df[
        (df.approved_at > TRAIN_END) & (df.approved_at <= TEST_END_A) & (df.available_at <= ASOF_TEST_A)
    ].copy()


def split_b(pool):
    """Whole calendar weeks alternate val/test: balanced over time, no week is shared."""
    day0 = pool.approved_at.dt.normalize().min()
    week = ((pool.approved_at.dt.normalize() - day0).dt.days // 7).to_numpy()
    is_val = (week % 2) == 0
    return pool[is_val], pool[~is_val]


def split_c(pool):
    """Order-level split by a stable hash (no random state; stays the same as data grows)."""
    h = pool.order_id.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 100)
    return pool[h < 50], pool[h >= 50]


# ----------------------------------------------------------------------------- metrics
def boot_ci(ids, y, risk, rng, n=N_BOOT):
    ids, y, risk = np.asarray(ids), np.asarray(y), np.asarray(risk)
    rec, ap = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try:
            r = evaluate(ids[i], y[i], risk[i])
        except InsufficientCohort:  # a resample with a single class
            continue
        rec.append(r["recall_at_10"])
        ap.append(r["pr_auc"])
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(rec), q(ap)


def row(split, part, model, frame, risk, rng):
    r = evaluate(frame.order_id, frame.late_label, risk)
    (rl, rh), (al, ah) = boot_ci(frame.order_id, frame.late_label, risk, rng)
    return {
        "split": split,
        "part": part,
        "model": model,
        "n": r["n"],
        "late_rate": round(r["prevalence"], 4),
        "recall@10": round(r["recall_at_10"], 3),
        "recall_ci": f"{rl:.3f}-{rh:.3f}",
        "precision@10": round(r["precision_at_10"], 3),
        "pr_auc": round(r["pr_auc"], 3),
        "pr_auc_ci": f"{al:.3f}-{ah:.3f}",
        "brier": round(r["brier"], 4),
        "mean_pred": round(float(np.mean(risk)), 4),
    }


# ----------------------------------------------------------------------------- shift diagnostics
def psi(a, b, bins=10):
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a) + 1e-6
    pb = np.histogram(b, edges)[0] / len(b) + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def tvd(a, b):
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    return float(0.5 * np.abs(pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).sum())


def shift_table(train, other, name):
    rows = [
        {"feature": c, "kind": "PSI", name: round(psi(train[c].astype(float), other[c].astype(float)), 3)}
        for c in NUMERIC
    ]
    rows += [{"feature": c, "kind": "TVD", name: round(tvd(train[c], other[c]), 3)} for c in CATEGORICAL]
    return pd.DataFrame(rows).set_index(["feature", "kind"])


def adversarial_auc(train, other, n=15_000):
    """How well can a model tell train rows from later rows?  0.5 = same distribution."""
    a = train.sample(min(n, len(train)), random_state=SEED)
    b = other.sample(min(n, len(other)), random_state=SEED)
    X = pd.concat([a, b])[FEATURE_COLUMNS]
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(
        make_hgb(), X, y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), method="predict_proba"
    )[:, 1]
    return float(roc_auc_score(y, p))


# ----------------------------------------------------------------------------- calibration
def calibration_effect(val, test, model_name, risk_val, risk_test):
    """Fit calibrators on val, judge on test (ranking is unchanged by construction)."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(risk_val, val.late_label)
    logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    platt = LogisticRegression(C=1e6).fit(logit(risk_val).reshape(-1, 1), val.late_label)
    return {
        "model": model_name,
        "brier_raw": round(brier_score_loss(test.late_label, risk_test), 4),
        "brier_isotonic": round(brier_score_loss(test.late_label, iso.predict(risk_test)), 4),
        "brier_platt": round(
            brier_score_loss(test.late_label, platt.predict_proba(logit(risk_test).reshape(-1, 1))[:, 1]), 4
        ),
        "mean_pred_raw": round(float(np.mean(risk_test)), 4),
        "mean_pred_platt": round(float(platt.predict_proba(logit(risk_test).reshape(-1, 1))[:, 1].mean()), 4),
        "observed_test": round(float(test.late_label.mean()), 4),
    }


# ----------------------------------------------------------------------------- main
def run(df: pd.DataFrame, out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    train = train_cohort(df)
    print(f"train: n={len(train)} late={train.late_label.mean():.4f}   (team reference: 43,238 / 0.0540)")
    pool = pool_cohort(df)

    val_a, test_a = split_a(df)
    print(f"A val : n={len(val_a)} late={val_a.late_label.mean():.4f} (reference 20,230 / 0.1258)")
    print(f"A test: n={len(test_a)} late={test_a.late_label.mean():.4f} (reference 13,028 / 0.0398)")
    splits = {
        "A_chronological": (val_a, test_a),
        "B_week_blocks": split_b(pool),
        "C_order_level": split_c(pool),
    }
    for name, (v, t) in splits.items():
        print(
            f"{name}: val n={len(v)} late={v.late_label.mean():.4f} | test n={len(t)} late={t.late_label.mean():.4f}"
        )

    # monthly prevalence of the labelled pool (context for everything below)
    month = pool.groupby(pool.approved_at.dt.strftime("%Y-%m")).late_label.agg(["size", "mean"])
    month.columns = ["orders", "late_rate"]
    print("\nMonthly late rate of the pool:\n", month.round(4))

    # fit once on train
    X, y = train[FEATURE_COLUMNS], train.late_label.astype(int)
    models = {"baseline": make_baseline().fit(X, y)}
    for name, factory in APPROACHES.items():
        models[name] = factory().fit(X, y)

    # metrics on every split
    rows, cal = [], []
    for sname, (v, t) in splits.items():
        for mname, m in models.items():
            rows.append(row(sname, "val", mname, v, score(m, v), rng))
            rows.append(row(sname, "test", mname, t, score(m, t), rng))
        for mname in APPROACHES:
            cal.append(
                {
                    "split": sname,
                    **calibration_effect(v, t, mname, score(models[mname], v), score(models[mname], t)),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics_by_split.csv", index=False)
    pd.DataFrame(cal).to_csv(out / "calibration_effect.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\nMetrics (95% bootstrap CI over orders):\n", res.to_string(index=False))
    print("\nCalibration fitted on val, judged on test:\n", pd.DataFrame(cal).to_string(index=False))

    # does the model ranking agree between val and test?
    pick = res[res.part == "val"].query("model != 'baseline'").sort_values("pr_auc").groupby("split").tail(1)
    print(
        "\nModel chosen by val PR-AUC per split:\n", pick[["split", "model", "pr_auc"]].to_string(index=False)
    )

    # distribution shift: train vs later periods
    shifts = shift_table(train, val_a, "train_vs_valA").join(shift_table(train, test_a, "train_vs_testA"))
    shifts = shifts.join(shift_table(train, pool, "train_vs_pool"))
    shifts.to_csv(out / "feature_shift.csv")
    print("\nFeature shift (PSI > 0.2 = large, 0.1-0.2 = moderate; TVD > 0.1 = notable):\n", shifts)
    adv = {
        "train_vs_valA": adversarial_auc(train, val_a),
        "train_vs_testA": adversarial_auc(train, test_a),
        "valA_vs_testA": adversarial_auc(val_a, test_a),
        "valB_vs_testB": adversarial_auc(*split_b(pool)),
        "valC_vs_testC": adversarial_auc(*split_c(pool)),
    }
    pd.Series(adv, name="adversarial_auc").round(3).to_csv(out / "adversarial_auc.csv")
    print("\nAdversarial validation AUC (0.5 = indistinguishable):", {k: round(v, 3) for k, v in adv.items()})
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    run(load_frame())
