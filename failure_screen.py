"""Screening failed sensors before gas testing: baseline resistance, process settings and 500x SEM features.

    python failure_screen.py   (after build_sem_dataset.py and explore_features.py)

Inputs per sensor: log baseline R and its square (failures sit at both ends), log ZnCl2 / current / time,
and one SEM feature set reduced to 5 PCA components inside each training fold.
Models: logistic (C=0.1, balanced) and random forest. Repeated stratified 5-fold on failed vs working.
Null: failure labels shuffled, best AUC over every input combination and model (so p corrects for the search).
Screening rule: exclude sensors whose out-of-fold risk is above the cut that catches 80% of failures.
Output: cnn_results/failure_screen/.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from explore_features import DATASET, OUT as EXPLORE, SEED

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
OUT = EXPLORE.parent / "failure_screen"
REPEATS = 5
PERMUTATIONS = 200
SEM_COMPONENTS = 5
CATCH = 0.8

CLASSIFIERS = {
    "logistic": lambda: LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
    "random forest": lambda: RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced",
                                                    random_state=SEED),
}


def make_model(n_plain, n_sem, classifier):
    """Scale the plain columns; scale + PCA the SEM columns (fitted on the training fold)."""
    blocks = []
    if n_plain:
        blocks.append(("plain", StandardScaler(), list(range(n_plain))))
    if n_sem:
        blocks.append(("sem", make_pipeline(StandardScaler(), PCA(SEM_COMPONENTS, random_state=SEED)),
                       list(range(n_plain, n_plain + n_sem))))
    return make_pipeline(ColumnTransformer(blocks), CLASSIFIERS[classifier]())


def oof_risk(X, n_plain, y, classifier, seed):
    out = np.zeros(len(y))
    for repeat in range(REPEATS):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed + repeat).split(X, y):
            model = make_model(n_plain, X.shape[1] - n_plain, classifier)
            out[test] += model.fit(X[train], y[train]).predict_proba(X[test])[:, 1] / REPEATS
    return out


def build_inputs(sensors, sem):
    log_r = np.log10(sensors.baseline_R_ohm.to_numpy())
    resistance = np.column_stack([log_r, (log_r - np.median(log_r)) ** 2])
    process = np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())
    inputs = {"resistance": (resistance, 2), "process": (process, 3),
              "resistance + process": (np.hstack([resistance, process]), 5)}
    for name, X in sem.items():
        inputs[f"SEM {name}"] = (X, 0)
        inputs[f"resistance + process + SEM {name}"] = (np.hstack([resistance, process, X]), 5)
    return inputs


def null_best(inputs, y, seed):
    shuffled = np.random.default_rng(seed).permutation(y)
    return max(roc_auc_score(shuffled, oof_risk(X, n, shuffled, c, seed))
               for X, n in inputs.values() for c in CLASSIFIERS)


def screening(risk, failed, good):
    cut = np.sort(risk[failed])[::-1][int(np.ceil(CATCH * failed.sum())) - 1]
    excluded = risk >= cut
    return {"failed_caught": int((excluded & failed).sum()), "working_excluded": int((excluded & ~failed).sum()),
            "good_excluded": int((excluded & good).sum()), "sensors_left": int((~excluded).sum()),
            "failed_rate_left": failed[~excluded].mean(), "good_rate_left": good[~excluded].mean()}


def main():
    pd.set_option("display.width", 240)
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["baseline_R_ohm"] = sensors.sensor.map(summary.median_baseline_R_ohm)
    failed, good = sensors.failed.to_numpy(), sensors.good.to_numpy()
    y = failed.astype(int)
    inputs = build_inputs(sensors, dict(np.load(EXPLORE / "sensor_features.npz")))
    print(f"{len(y)} sensors, {y.sum()} failed; untested: failed rate {failed.mean():.0%}, "
          f"good rate {good.mean():.0%}", flush=True)

    rows, risks = [], {}
    for name, (X, n_plain) in inputs.items():
        for classifier in CLASSIFIERS:
            risk = oof_risk(X, n_plain, y, classifier, SEED)
            risks[(name, classifier)] = risk
            rows.append({"inputs": name, "model": classifier, "failure_auc": roc_auc_score(y, risk),
                         **screening(risk, failed, good)})
            print(f"{name:45s} {classifier:14s} AUC {rows[-1]['failure_auc']:.3f}", flush=True)

    null = np.array(Parallel(n_jobs=12)(delayed(null_best)(inputs, y, SEED + 1000 + k) for k in range(PERMUTATIONS)))
    table = pd.DataFrame(rows)
    table["p_best_of_all"] = [(1 + (null >= a).sum()) / (PERMUTATIONS + 1) for a in table.failure_auc]
    print(f"\nnull: best of {len(rows)} on shuffled labels, mean {null.mean():.3f}, 95th pct {np.percentile(null, 95):.3f}")
    table.sort_values("failure_auc", ascending=False).to_csv(OUT / "failure_screen.csv", index=False)
    sem_rows = table.inputs.str.startswith("SEM")
    combo_rows = table.inputs.str.startswith("resistance + process + SEM")
    summary_rows = pd.concat([table[~sem_rows & ~combo_rows],
                              table[sem_rows].nlargest(2, "failure_auc"),
                              table[combo_rows].nlargest(2, "failure_auc"),
                              table[combo_rows].nsmallest(1, "failure_auc")])
    print(summary_rows.round(3).to_string(index=False))
    print("\ncombined with SEM, AUC across the 8 SEM feature sets:")
    print(table[combo_rows].groupby("model").failure_auc.describe().round(3))

    best = table.sort_values("failure_auc").iloc[-1]
    risk = risks[(best.inputs, best.model)]
    view = sensors[["sensor", "tier_name", "baseline_R_ohm"]].assign(risk=risk).sort_values("risk", ascending=False)
    view.to_csv(OUT / "failure_screen_risk.csv", index=False)
    print(f"\nbest: {best.inputs} / {best.model}; failed sensors with the lowest risk (missed by the screen):")
    print(view[view.tier_name == "failed"].tail(5).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
