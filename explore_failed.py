"""With the 21 visually failed sensors identified: what predicts failure, and what predicts SNR among
the sensors that work?

    python explore_failed.py   (after build_sem_dataset.py and explore_features.py)

Output: cnn_results/explore/failed/.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2_contingency, spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from build_sem_dataset import FAILED_SENSORS
from explore_binary import best_null_auc, repeated_scores
from explore_features import (DATASET, OUT as EXPLORE, SEED, _BinnedRidge, cross_validate, score,
                              tuned_logistic)
from explore_magnification import loso_hat, spearman_rows
from explore_process import FACTORS, compare_models, deviation, load_sensors, loo_hat

warnings.filterwarnings("ignore")

OUT = EXPLORE / "failed"
PERMUTATIONS = 5000


def permutation_auc(H, y, rng):
    """LOO AUC of a linear smoother and its permutation p."""
    observed = roc_auc_score(y, H @ y)
    null = np.array([roc_auc_score(p, H @ p) for p in (rng.permutation(y) for _ in range(2000))])
    return observed, (1 + (null >= observed).sum()) / 2001


def failure_vs_process(frame, rng):
    y = frame.failed.astype(float).to_numpy()
    rows = []
    for factor in FACTORS:
        table = pd.crosstab(frame[factor], frame.failed)
        stat = chi2_contingency(table)[0]
        null = [chi2_contingency(pd.crosstab(frame[factor].to_numpy(), rng.permutation(frame.failed.to_numpy())))[0]
                for _ in range(2000)]
        p = (1 + (np.array(null) >= stat).sum()) / 2001
        print(f"failed by {factor}: " + ", ".join(f"{level}: {row[True]}/{row.sum()}" for level, row in table.iterrows())
              + f"  (permutation chi2 p {p:.3f})", flush=True)
        rows.append({"test": f"failure ~ {factor} (chi2)", "p": p})

    z = lambda c: ((np.log10(frame[c]) - np.log10(frame[c]).mean()) / np.log10(frame[c]).std()).to_numpy()
    c, i, t = z("ZnCl2_M"), z("current_uA"), z("time_s")
    designs = {"log-linear C, I, t": np.stack([c, i, t], 1),
               "log-linear + all pairs": np.stack([c, i, t, c * i, c * t, i * t], 1),
               "charge (I x t)": np.log10(frame.current_uA * frame.time_s).to_numpy()[:, None],
               "categorical mains": np.hstack([deviation(frame[f]) for f in FACTORS])}
    for name, X in designs.items():
        auc, p = permutation_auc(loo_hat(X, ridge=1.0), y, rng)
        rows.append({"test": f"failure ~ {name} (LOO AUC)", "auc": auc, "p": p})
        print(rows[-1], flush=True)

    X = np.stack([c, i, t], 1)

    def forest_scores(labels):
        out = np.zeros(len(labels))
        for held in range(len(labels)):
            keep = np.arange(len(labels)) != held
            model = RandomForestClassifier(200, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
            out[held] = model.fit(X[keep], labels[keep]).predict_proba(X[held:held + 1])[0, 1]
        return out

    observed = roc_auc_score(y, forest_scores(y))
    shuffles = [rng.permutation(y) for _ in range(200)]
    null = Parallel(n_jobs=12)(delayed(lambda s: roc_auc_score(s, forest_scores(s)))(s) for s in shuffles)
    rows.append({"test": "failure ~ random forest on C, I, t (LOO AUC)", "auc": observed,
                 "p": (1 + (np.array(null) >= observed).sum()) / 201})
    print(rows[-1], flush=True)
    return rows


def failure_vs_images(sensors, features):
    y = sensors.failed.astype(int).to_numpy()
    rows = []
    for name, X in features.items():
        auc, balanced = repeated_scores(X, y)
        rows.append({"test": f"failure ~ {name} (repeated CV AUC)", "auc": auc, "balanced_accuracy": balanced})
        print(rows[-1], flush=True)
    null = np.array(Parallel(n_jobs=12)(delayed(best_null_auc)(features, y, SEED + k) for k in range(200)))
    best = max(r["auc"] for r in rows)
    rows.append({"test": f"failure ~ images: null of best of {len(features)}", "auc": null.mean(),
                 "null_95pct": np.percentile(null, 95), "p": (1 + (null >= best).sum()) / 201})
    print(rows[-1], flush=True)
    return rows


def working_snr_vs_images(sensors, features, rng):
    """LOO ridge on 3 whitened components; null is the best of all feature sets."""
    work = ~sensors.failed.to_numpy()
    y = sensors.log10_snr.to_numpy()[work]
    permuted = np.stack([rng.permutation(y) for _ in range(PERMUTATIONS)])
    rows, nulls = [], []
    for name, X in features.items():
        H = loso_hat(X[work])
        pred = H @ y
        rho = spearmanr(y, pred).statistic
        nulls.append(spearman_rows(permuted, permuted @ H.T))
        rows.append({"test": f"working log SNR ~ {name}", "sensors": int(work.sum()), "spearman": rho,
                     "r2": 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
                     "p": (1 + (nulls[-1] >= rho).sum()) / (PERMUTATIONS + 1)})
    family = np.max(nulls, axis=0)
    for row in rows:
        row["p_family"] = (1 + (family >= row["spearman"]).sum()) / (PERMUTATIONS + 1)
        print(row, flush=True)
    return rows


def five_class(sensors, features):
    rows = []
    for name, X in features.items():
        rows.append({"test": f"5-class ~ {name}", **score(sensors, *cross_validate(X, sensors, tuned_logistic, _BinnedRidge))})
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)
    log_process = np.log10(sensors[list(FACTORS)].to_numpy())
    forest_c = lambda: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
    forest_r = lambda: RandomForestRegressor(500, min_samples_leaf=2, random_state=SEED)
    rows.append({"test": "5-class ~ process (forest)", **score(sensors, *cross_validate(log_process, sensors, forest_c, forest_r))})
    majority = np.full(len(sensors), sensors.snr_class.mode().iloc[0])
    rows.append({"test": "5-class majority (in-sample)", **score(sensors, majority, None)})
    for row in rows[-2:]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    return rows


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    frame = load_sensors()
    frame["failed"] = frame.sensor.isin(FAILED_SENSORS)
    print(f"{len(frame)} sensors, {frame.failed.sum()} failed", flush=True)
    rows = failure_vs_process(frame, rng)

    working = frame[~frame.failed].reset_index(drop=True)
    models = compare_models(working, "log_snr", rng, f"working only ({len(working)})")
    models.to_csv(OUT / "working_snr_process_models.csv", index=False)
    print(models.round(3).to_string(), flush=True)

    sensors = pd.read_csv(DATASET / "sensors.csv")
    features = dict(np.load(EXPLORE / "sensor_features.npz"))
    rows += failure_vs_images(sensors, features)
    rows += working_snr_vs_images(sensors, features, rng)
    rows += five_class(sensors, features)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "failed_results.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
