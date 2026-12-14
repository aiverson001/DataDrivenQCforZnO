"""Binary task: above LOQ (rounded SNR > 10, classes 2-4) vs below LOQ (classes 0-1), sensor level.

    python explore_binary.py

Fixed features get repeated CV and a permutation null of the best feature set, so choosing the best
of several is accounted for. Both CNNs from explore_cnn.py then run on the dataset's five folds.
Output: cnn_results/explore/binary_results.csv, binary_cnn_<variant>_predictions.csv.
"""
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import explore_cnn
import train_cnn
from explore_features import DATASET, OUT, SEED

warnings.filterwarnings("ignore")

BINARY_NAMES = ("below_LOQ", "above_LOQ")
REPEATS = 5
PERMUTATIONS = 200


def repeated_scores(X, y):
    """Mean out-of-fold AUC and balanced accuracy over repeated stratified 5-fold CV."""
    aucs, balanced = [], []
    for repeat in range(REPEATS):
        probabilities = np.zeros(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED + repeat).split(X, y):
            model = make_pipeline(StandardScaler(), PCA(10, random_state=SEED),
                                  LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
            probabilities[test] = model.fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        aucs.append(roc_auc_score(y, probabilities))
        balanced.append(balanced_accuracy_score(y, probabilities > 0.5))
    return float(np.mean(aucs)), float(np.mean(balanced))


def best_null_auc(features, y, seed):
    shuffled = np.random.default_rng(seed).permutation(y)
    return max(repeated_scores(X, shuffled)[0] for X in features.values())


def main():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    y = (sensors.snr_class.to_numpy() >= 2).astype(int)
    ok = ~sensors.failed.to_numpy()  # failed sensors are below_LOD whatever their SNR
    assert (y[ok] == (sensors.snr_rounded.to_numpy()[ok] > 10)).all() and (y[~ok] == 0).all()
    print(f"below LOQ {(y == 0).sum()} sensors, above LOQ {(y == 1).sum()}", flush=True)

    features = dict(np.load(OUT / "sensor_features.npz"))
    rows = []
    for name, X in features.items():
        auc, balanced = repeated_scores(X, y)
        rows.append({"model": name, "auc": auc, "balanced_accuracy": balanced})
        print(rows[-1], flush=True)

    null = np.array(Parallel(n_jobs=12)(delayed(best_null_auc)(features, y, SEED + i)
                                        for i in range(PERMUTATIONS)))
    best = max(row["auc"] for row in rows)
    p = (1 + (null >= best).sum()) / (PERMUTATIONS + 1)
    print(f"best AUC {best:.3f}; null of best-of-{len(features)}: mean {null.mean():.3f}, "
          f"95th pct {np.percentile(null, 95):.3f}, p {p:.3f}", flush=True)
    rows.append({"model": "null of best fixed-feature set", "auc": null.mean(), "p_best": p})

    # Same CNN code, two classes. Validation sensors stay stratified on the five SNR classes.
    explore_cnn.CLASS_NAMES = BINARY_NAMES
    train_cnn.CLASS_NAMES = BINARY_NAMES
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    images, manifest = train_cnn.load_patches(device)
    images = torch.cat([F.avg_pool2d(b.float(), 2).round().to(torch.uint8) for b in images.split(256)])
    torch.cuda.empty_cache()
    manifest = manifest.assign(snr_class=(manifest.snr_class >= 2).astype(int))

    for variant in explore_cnn.VARIANTS:
        scores = []
        for fold in range(5):
            result, _, best_epoch = explore_cnn.train_fold(variant, fold, images, manifest, sensors, device)
            scores.append(result)
            print(f"{variant} fold {fold}: best epoch {best_epoch}, "
                  f"accuracy {(result.snr_class == result.pred_class).mean():.3f}", flush=True)
        pooled = pd.concat(scores)
        pooled.to_csv(OUT / f"binary_cnn_{variant}_predictions.csv", index=False)
        rows.append({"model": f"CNN {variant}", "auc": roc_auc_score(pooled.snr_class, pooled.p_above_LOQ),
                     "balanced_accuracy": balanced_accuracy_score(pooled.snr_class, pooled.pred_class),
                     "accuracy": (pooled.snr_class == pooled.pred_class).mean()})
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "binary_results.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
