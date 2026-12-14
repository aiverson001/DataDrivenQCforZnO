"""Visual grades: failed (failed_sensor_plots/), good (good_sensor_plots/) and the other working sensors.

    python explore_tiers.py   (after build_sem_dataset.py and explore_features.py)

1. Failure from images with nonlinear models, and failure split into low- and high-resistance devices.
2. Good vs other working sensors, from images and from process settings.
Output: cnn_results/explore/failed/tier_results.csv.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from explore_features import DATASET, OUT as EXPLORE, SEED

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
OUT = EXPLORE / "failed"
REPEATS = 3
PERMUTATIONS = 100
LOW_R_OHM = 1000

MODELS = {
    "logistic": lambda: make_pipeline(StandardScaler(), PCA(10, random_state=SEED),
                                      LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)),
    "kNN (k=7)": lambda: make_pipeline(StandardScaler(), PCA(10, random_state=SEED), KNeighborsClassifier(7)),
    "random forest": lambda: make_pipeline(StandardScaler(), PCA(10, random_state=SEED),
                                           RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced",
                                                                  random_state=SEED)),
}


def repeated_auc(X, y, make):
    aucs = []
    for repeat in range(REPEATS):
        scores = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED + repeat).split(X, y):
            scores[test] = make().fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, scores))
    return float(np.mean(aucs))


def best_of_null(features, y, seed):
    shuffled = np.random.default_rng(seed).permutation(y)
    return max(repeated_auc(X, shuffled, make) for X in features.values() for make in MODELS.values())


def grid(task, features, y):
    rows = [{"task": task, "features": name, "model": model, "positives": int(y.sum()), "n": len(y),
             "auc": repeated_auc(X, y, make)}
            for name, X in features.items() for model, make in MODELS.items()]
    null = np.array(Parallel(n_jobs=12)(delayed(best_of_null)(features, y, SEED + k) for k in range(PERMUTATIONS)))
    best = max(r["auc"] for r in rows)
    for row in rows:
        row["p_best_of_all"] = (1 + (null >= row["auc"]).sum()) / (PERMUTATIONS + 1)
    print(f"{task}: best AUC {best:.3f}, null of best-of-{len(rows)} mean {null.mean():.3f}, "
          f"95th pct {np.percentile(null, 95):.3f}", flush=True)
    return rows


def main():
    pd.set_option("display.width", 220)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    good = {p.stem for p in (HERE / "good_sensor_plots").glob("*.png")}
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["good"] = sensors.sensor.isin(good)
    sensors["R0"] = sensors.sensor.map(summary.median_baseline_R_ohm)
    features = dict(np.load(EXPLORE / "sensor_features.npz"))
    log_process = np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())

    failed = sensors.failed.to_numpy()
    low = failed & (sensors.R0.to_numpy() < LOW_R_OHM)
    print(f"failed {failed.sum()}: below {LOW_R_OHM} ohm {low.sum()}, above {(failed & ~low).sum()}; "
          f"good {sensors.good.sum()}", flush=True)
    rows = []
    rows += grid("failed vs working", features, failed.astype(int))
    rows += grid("low-R failed vs working", {k: v[~(failed & ~low)] for k, v in features.items()},
                 low[~(failed & ~low)].astype(int))
    rows += grid("high-R failed vs working", {k: v[~low] for k, v in features.items()},
                 (failed & ~low)[~low].astype(int))
    rows += grid("good vs other working", {k: v[~failed] for k, v in features.items()},
                 sensors.good.to_numpy()[~failed].astype(int))
    for task, keep, y in (("failed vs working", np.ones(len(sensors), bool), failed),
                          ("good vs other working", ~failed, sensors.good.to_numpy())):
        for model, make in MODELS.items():
            make_raw = lambda make=make: make().set_params(pca=None)
            rows.append({"task": task, "features": "process (log C, I, t)", "model": model,
                         "positives": int(y[keep].sum()), "n": int(keep.sum()),
                         "auc": repeated_auc(log_process[keep], y[keep].astype(int), make_raw)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tier_results.csv", index=False)
    summary_view = table.sort_values("auc", ascending=False).groupby("task").head(4)
    print(summary_view.round(3).to_string(index=False))
    print(table.groupby("task").auc.agg(["min", "median", "max"]).round(3))


if __name__ == "__main__":
    main()
