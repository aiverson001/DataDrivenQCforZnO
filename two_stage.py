"""Two-stage tier model from 500x SEM features, evaluated by nested sensor-level CV.

    python two_stage.py   (after build_sem_dataset.py and explore_features.py)

Stage 1: failed vs working (logistic on 10 PCA components, balanced classes).
Stage 2: log10 SNR of working sensors (ridge on 3 whitened PCA components); a sensor is called good when
its predicted SNR is in the top share of the training working sensors equal to the training share of good.
Each stage picks its feature set by inner CV on the training sensors only, so the outer score is honest.
The null reruns the whole pipeline with the sensor labels (tier and SNR together) shuffled.
Output: cnn_results/two_stage/.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_sem_dataset import TIER_NAMES
from explore_features import DATASET, OUT as EXPLORE, SEED
from explore_magnification import loso_hat

warnings.filterwarnings("ignore")

OUT = EXPLORE.parent / "two_stage"
REPEATS = 10
PERMUTATIONS = 200
N_COMPONENTS = 3
RIDGE_ALPHA = 1.0


def stage1_model(n_features):
    steps = [StandardScaler()]
    if n_features > 10:
        steps.append(PCA(10, random_state=SEED))
    return make_pipeline(*steps, LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def fit_ridge(X, y):
    """PCA + ridge, as in loso_hat. Returns a predict function."""
    centre, scale = X.mean(0), X.std(0) + 1e-9
    U, S, Vt = np.linalg.svd((X - centre) / scale, full_matrices=False)
    k = min(N_COMPONENTS, X.shape[1])
    Z = U[:, :k] * np.sqrt(len(X) - 1)
    w = np.linalg.solve(Z.T @ Z + RIDGE_ALPHA * np.eye(k), Z.T @ (y - y.mean()))
    return lambda X_new: y.mean() + (((X_new - centre) / scale) @ Vt[:k].T / S[:k] * np.sqrt(len(X) - 1)) @ w


def pick_stage1(features, y, seed):
    """Feature set with the best inner 5-fold AUC."""
    best, best_auc = None, -1
    for name, X in features.items():
        scores = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
            scores[test] = stage1_model(X.shape[1]).fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        auc = roc_auc_score(y, scores)
        if auc > best_auc:
            best, best_auc = name, auc
    return best


def pick_stage2(features, y):
    """Feature set with the best inner leave-one-out Spearman."""
    rho = {name: spearmanr(y, loso_hat(X) @ y).statistic for name, X in features.items()}
    return max(rho, key=rho.get)


def run_fold(features, failed, log_snr, good, train, test, seed):
    out = {}
    tr = {k: v[train] for k, v in features.items()}
    name1 = pick_stage1(tr, failed[train].astype(int), seed)
    model = stage1_model(features[name1].shape[1]).fit(features[name1][train], failed[train].astype(int))
    out["p_failed"] = model.predict_proba(features[name1][test])[:, 1]

    work = train[~failed[train]]
    name2 = pick_stage2({k: v[work] for k, v in features.items()}, log_snr[work])
    predict = fit_ridge(features[name2][work], log_snr[work])
    out["pred_log_snr"] = predict(features[name2][test])
    threshold = np.quantile(predict(features[name2][work]), 1 - good[work].mean())
    out["called_good"] = out["pred_log_snr"] > threshold
    out["stage1_features"], out["stage2_features"] = name1, name2
    return out


def run_pipeline(features, failed, log_snr, good, splits, seed):
    """Out-of-fold predictions for one set of outer splits."""
    n = len(failed)
    p_failed, pred, called = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    picks = []
    for fold, (train, test) in enumerate(splits):
        r = run_fold(features, failed, log_snr, good, train, test, seed + fold)
        p_failed[test], pred[test], called[test] = r["p_failed"], r["pred_log_snr"], r["called_good"]
        picks.append((r["stage1_features"], r["stage2_features"]))
    tier = np.where(p_failed > 0.5, 0, np.where(called, 2, 1))
    return p_failed, pred, tier, picks


def metrics(failed, log_snr, good, p_failed, pred, tier):
    true_tier = np.where(failed, 0, np.where(good, 2, 1))
    w = ~failed
    return {
        "stage1_auc": roc_auc_score(failed, p_failed),
        "stage1_balanced_acc": balanced_accuracy_score(failed, p_failed > 0.5),
        "stage2_spearman": spearmanr(log_snr[w], pred[w]).statistic,
        "stage2_r2": 1 - ((log_snr[w] - pred[w]) ** 2).sum() / ((log_snr[w] - log_snr[w].mean()) ** 2).sum(),
        "stage2_good_auc": roc_auc_score(good[w], pred[w]),
        "tier_balanced_acc": balanced_accuracy_score(true_tier, tier),
        "tier_acc": (true_tier == tier).mean(),
        "tier_balanced_acc_if_stage1_perfect": balanced_accuracy_score(
            true_tier, np.where(failed, 0, np.where(tier == 2, 2, 1))),
    }


def repeated(features, failed, log_snr, good, seed):
    y = np.where(failed, 0, np.where(good, 2, 1))
    rows = []
    for repeat in range(REPEATS):
        splits = list(StratifiedKFold(5, shuffle=True, random_state=seed + repeat).split(y, y))
        p, pred, tier, _ = run_pipeline(features, failed, log_snr, good, splits, seed + 100 * repeat)
        rows.append(metrics(failed, log_snr, good, p, pred, tier))
    return pd.DataFrame(rows).mean()


def null_run(features, failed, log_snr, good, k):
    order = np.random.default_rng(SEED + 1000 + k).permutation(len(failed))
    return repeated(features, failed[order], log_snr[order], good[order], SEED + 1000 + k)


def evaluate(label, features, failed, log_snr, good, sensors):
    print(f"\n=== {label} ===", flush=True)
    # The dataset's own folds
    splits = [(np.flatnonzero(sensors.fold != f), np.flatnonzero(sensors.fold == f)) for f in range(5)]
    p, pred, tier, picks = run_pipeline(features, failed, log_snr, good, splits, SEED)
    fixed = metrics(failed, log_snr, good, p, pred, tier)
    true_tier = np.where(failed, 0, np.where(good, 2, 1))
    print("dataset folds:", {k: round(v, 3) for k, v in fixed.items()})
    print("feature sets picked per fold (stage 1, stage 2):", picks)
    print(pd.DataFrame(confusion_matrix(true_tier, tier, labels=[0, 1, 2]),
                       index=[f"true {t}" for t in TIER_NAMES], columns=[f"pred {t}" for t in TIER_NAMES]))
    predictions = sensors[["sensor", "fold", "tier_name", "snr"]].assign(
        p_failed=p, pred_snr=10 ** pred, pred_tier=[TIER_NAMES[t] for t in tier])

    observed = repeated(features, failed, log_snr, good, SEED)
    null = pd.DataFrame(Parallel(n_jobs=12)(delayed(null_run)(features, failed, log_snr, good, k)
                                            for k in range(PERMUTATIONS)))
    table = pd.DataFrame({"observed": observed, "null_mean": null.mean(), "null_95pct": null.quantile(0.95),
                          "p": [(1 + (null[c] >= observed[c]).sum()) / (PERMUTATIONS + 1) for c in observed.index]})
    print(f"repeated 5-fold x {REPEATS}, null of {PERMUTATIONS} label shuffles:")
    print(table.round(3).to_string())
    return table.assign(features=label), predictions.assign(features=label)


def main():
    pd.set_option("display.width", 220)
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    failed, good = sensors.failed.to_numpy(), sensors.good.to_numpy()
    log_snr = sensors.log10_snr.to_numpy()
    print(f"{len(sensors)} sensors: " + ", ".join(f"{t} {(sensors.tier_name == t).sum()}" for t in TIER_NAMES))

    images = dict(np.load(EXPLORE / "sensor_features.npz"))
    process = {"process": np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())}
    tables, predictions = zip(evaluate("SEM images (8 feature sets)", images, failed, log_snr, good, sensors),
                              evaluate("process settings (log C, I, t)", process, failed, log_snr, good, sensors))
    pd.concat(tables).to_csv(OUT / "two_stage_metrics.csv")
    pd.concat(predictions).to_csv(OUT / "two_stage_predictions.csv", index=False)


if __name__ == "__main__":
    main()
