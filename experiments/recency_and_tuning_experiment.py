"""Experiment 2: (D) does training on more recent data help, and (T) does hyper-parameter search help?

Builds on experiments/val_test_split_experiment.py (same cutoffs, same week-block split "B").
Read-only: SELECTs only, nothing is registered in MLflow, no repo code is changed.

  D  Recency.  Train A = team's cohort (orders to Jan 2018).  Train D = a later train_end.
     Both models are scored on the SAME later val/test orders (week blocks), so the comparison is
     like the candidate/champion gate: identical IDs, same metrics.

  T  Tuning.   Random search on VALIDATION ONLY (train cohort A, val/test = week blocks B).
     The default model is trial 0.  The test part is scored once, for the default and the winner,
     and the winner is run through the contract gates against the default.

Run (repo root, venv active, .env exported):
    python experiments/recency_and_tuning_experiment.py 2>&1 | tee /tmp/exp2_out.txt
Optional: N_ITER_HGB=25 N_ITER_LR=12 (defaults).  Outputs: artifacts/val_test_experiment/
"""

from __future__ import annotations

import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import val_test_split_experiment as E
from scipy.stats import loguniform, randint
from sklearn.model_selection import ParameterSampler

from promiseops.data import FEATURE_COLUMNS
from promiseops.model.metrics import evaluate, gate_results
from promiseops.model.pipelines import APPROACHES, make_baseline

OUT = Path("artifacts/val_test_experiment")
N_ITER = {
    "logistic_regression": int(os.environ.get("N_ITER_LR", "12")),
    "hist_gradient_boosting": int(os.environ.get("N_ITER_HGB", "25")),
}
SPACES = {
    "logistic_regression": {"model__C": loguniform(1e-3, 1e2)},
    "hist_gradient_boosting": {
        "model__learning_rate": loguniform(0.02, 0.2),
        "model__max_iter": randint(100, 601),
        "model__max_leaf_nodes": randint(8, 64),
        "model__min_samples_leaf": randint(20, 301),
        "model__l2_regularization": loguniform(1e-2, 1e2),
    },
}
D_TRAIN_ENDS = ("2018-03-31T23:59:59-03:00", "2018-04-30T23:59:59-03:00")


def fit_all(train):
    X, y = train[FEATURE_COLUMNS], train.late_label.astype(int)
    models = {"baseline": make_baseline().fit(X, y)}
    for name, factory in APPROACHES.items():
        models[name] = factory().fit(X, y)
    return models


def add_lift(r):
    r["lift@10"] = round(r["precision@10"] / r["late_rate"], 2)
    return r


# ----------------------------------------------------------------------------- D: recency
def recency(df, models_a, rng):
    rows = []
    for end in D_TRAIN_ENDS:
        te = E._t(end)
        mature = te - timedelta(days=E.MATURITY_DAYS)
        tr = df[(df.approved_at >= E.TRAIN_START) & (df.approved_at <= mature) & (df.available_at <= te)]
        pool = df[
            (df.approved_at > te) & (df.approved_at <= E.TEST_END_A) & (df.available_at <= E.ASOF_TEST_A)
        ].copy()
        val, test = E.split_b(pool)
        print(
            f"\n[D] train_end={te.date()}: train n={len(tr)} late={tr.late_label.mean():.4f} | "
            f"pool n={len(pool)} val n={len(val)} ({val.late_label.mean():.4f}) test n={len(test)} ({test.late_label.mean():.4f})"
        )
        models_d = fit_all(tr)
        for tag, models, trn in (("A (to Jan-2018)", models_a, None), (f"D (to {te.date()})", models_d, tr)):
            for part, fr in (("val", val), ("test", test)):
                for name in APPROACHES:
                    r = E.row(f"pool_after_{te.date()}", part, name, fr, E.score(models[name], fr), rng)
                    r["train"] = tag
                    rows.append(add_lift(r))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "recency_results.csv", index=False)
    cols = [
        "split",
        "part",
        "model",
        "train",
        "n",
        "late_rate",
        "recall@10",
        "recall_ci",
        "lift@10",
        "pr_auc",
        "pr_auc_ci",
        "brier",
        "mean_pred",
    ]
    print("\n[D] Same val/test orders, two different training windows:\n", res[cols].to_string(index=False))
    return res


# ----------------------------------------------------------------------------- T: tuning
def tuning(train, val, test, rng):
    X, y = train[FEATURE_COLUMNS], train.late_label.astype(int)
    all_trials, winners = [], {}
    for name, factory in APPROACHES.items():
        trials = [{}] + list(ParameterSampler(SPACES[name], n_iter=N_ITER[name], random_state=E.SEED))
        results = []
        t0 = time.time()
        for i, params in enumerate(trials):
            model = factory().set_params(**params).fit(X, y)
            m = evaluate(val.order_id, val.late_label, E.score(model, val))
            results.append(
                {
                    "model": name,
                    "trial": i,
                    "is_default": i == 0,
                    "params": {
                        k.replace("model__", ""): (
                            round(float(v), 5) if not isinstance(v, (int, np.integer)) else int(v)
                        )
                        for k, v in params.items()
                    },
                    "val_pr_auc": m["pr_auc"],
                    "val_recall@10": m["recall_at_10"],
                    "val_brier": m["brier"],
                }
            )
        print(f"[T] {name}: {len(trials)} trials in {time.time() - t0:.0f}s")
        all_trials += results
        best = max(results, key=lambda r: r["val_pr_auc"])
        winners[name] = (best, trials[best["trial"]])
    trials_df = pd.DataFrame(all_trials)
    trials_df.to_csv(OUT / "tuning_trials.csv", index=False)
    top = trials_df.sort_values("val_pr_auc", ascending=False).groupby("model").head(4)
    print("\n[T] Top trials by VALIDATION PR-AUC (trial 0 = default):\n", top.to_string(index=False))

    # test is scored once: default vs winner, per approach
    rows, gate_rows = [], []
    for name, factory in APPROACHES.items():
        best, params = winners[name]
        default = factory().fit(X, y)
        tuned = factory().set_params(**params).fit(X, y)
        for tag, m in (("default", default), (f"tuned(trial {best['trial']})", tuned)):
            r = E.row("B_week_blocks", "test", f"{name}:{tag}", test, E.score(m, test), rng)
            rows.append(add_lift(r))
        cand = evaluate(test.order_id, test.late_label, E.score(tuned, test))
        champ = evaluate(test.order_id, test.late_label, E.score(default, test))
        gate_rows.append({"model": name, "winner_trial": best["trial"], **gate_results(cand, champ)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tuning_test_results.csv", index=False)
    cols = [
        "model",
        "n",
        "late_rate",
        "recall@10",
        "recall_ci",
        "lift@10",
        "pr_auc",
        "pr_auc_ci",
        "brier",
        "mean_pred",
    ]
    print(
        "\n[T] TEST (week blocks), default vs validation-selected winner:\n", res[cols].to_string(index=False)
    )
    print(
        "\n[T] Contract gates, tuned vs default on identical test orders "
        "(recall may not drop; PR-AUC may drop <= 0.02; Brier may rise <= 0.005):\n",
        pd.DataFrame(gate_rows).to_string(index=False),
    )
    return res


def run(df, out=OUT):
    global OUT
    OUT = out
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(E.SEED)
    train = E.train_cohort(df)
    pool = E.pool_cohort(df)
    val_b, test_b = E.split_b(pool)
    print(f"train A n={len(train)} | pool B val n={len(val_b)} test n={len(test_b)}")
    models_a = fit_all(train)
    recency(df, models_a, rng)
    tuning(train, val_b, test_b, rng)
    print(f"\nSaved to {OUT}/")


if __name__ == "__main__":
    run(E.load_frame())
