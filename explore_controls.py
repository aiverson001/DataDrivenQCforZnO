"""Positive controls: what do the SEM images predict, if not SNR? Run after explore_features.py.

Output: cnn_results/explore/control_results.csv.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from explore_features import (DATASET, METRICS, OUT, SEED, Patches, _BinnedRidge, embed, sensor_means,
                              tuned_logistic)

warnings.filterwarnings("ignore")


def out_of_fold(X, y, folds, make):
    pred = np.empty(len(y), dtype=np.asarray(y).dtype)
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        pred[test] = make().fit(X[train], y[train]).predict(X[test])
    return pred


def fresh_folds(y, n=5):
    """Folds stratified on this target; the dataset folds are stratified on SNR class only."""
    smallest = pd.Series(y).value_counts().min()
    splitter = StratifiedKFold(min(n, smallest), shuffle=True, random_state=SEED)
    folds = np.zeros(len(y), int)
    for fold, (_, test) in enumerate(splitter.split(y, y)):
        folds[test] = fold
    return folds


def sensor_electrical(sensors):
    r = pd.read_excel(METRICS, sheet_name="Responses")
    r = r[r.excluded_reason.isna()].assign(delta=lambda d: d.peak_delta_R_ohm.abs(),
                                           rel=lambda d: d.relative_response_peak_pct.abs())
    table = r.groupby("file")[["baseline_R_ohm", "noise_std_ohm", "delta", "rel"]].median()
    return np.log10(table.reindex(sensors.sensor).clip(lower=1e-9))


def main():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    manifest = pd.read_csv(DATASET / "manifest.csv")
    cached = dict(np.load(OUT / "sensor_features.npz"))
    feature_sets = {"rn50_patch_l3": cached["rn50_patch_l3"], "handcrafted": cached["handcrafted_no_intensity"]}
    rows = []

    # Process settings and SEM session as classification targets.
    session = manifest.drop_duplicates("sensor").set_index("sensor").session.reindex(sensors.sensor).to_numpy()
    common = pd.Series(session).map(pd.Series(session).value_counts()) >= 5
    targets = {"ZnCl2_M": (sensors.ZnCl2_M.astype(str).to_numpy(), np.ones(len(sensors), bool)),
               "current_uA": (sensors.current_uA.astype(str).to_numpy(), np.ones(len(sensors), bool)),
               "time_s": (sensors.time_s.astype(str).to_numpy(), np.ones(len(sensors), bool)),
               "session (5+ sensors)": (session, common.to_numpy())}
    for target, (y, keep) in targets.items():
        for name, X in feature_sets.items():
            pred = out_of_fold(X[keep], y[keep], fresh_folds(y[keep]), tuned_logistic)
            rows.append({"control": f"predict {target}", "features": name,
                         "balanced_accuracy": balanced_accuracy_score(y[keep], pred),
                         "chance": 1 / len(set(y[keep]))})
            print(rows[-1], flush=True)

    # Binary versions of the SNR task, on freshly stratified folds.
    binary = {"SNR>10": sensors.snr_rounded.to_numpy() > 10, "SNR>20": sensors.snr_rounded.to_numpy() > 20,
              "not below_LOD": sensors.snr_class.to_numpy() > 0, "ultra_good": sensors.snr_class.to_numpy() == 4}
    for target, y in binary.items():
        y = y.astype(int)
        for name, X in feature_sets.items():
            pred = out_of_fold(X, y, fresh_folds(y), tuned_logistic)
            rows.append({"control": f"binary {target}", "features": name,
                         "balanced_accuracy": balanced_accuracy_score(y, pred), "chance": 0.5})
            print(rows[-1], flush=True)

    # What SNR is made of, and whether morphology tracks any electrical quantity better than SNR.
    electrical = sensor_electrical(sensors)
    log_noise, log_delta = electrical.noise_std_ohm.to_numpy(), electrical.delta.to_numpy()
    log_snr = sensors.log10_snr.to_numpy()
    print("corr(log SNR, log |dR|)", np.corrcoef(log_snr, log_delta)[0, 1],
          "corr(log SNR, log noise)", np.corrcoef(log_snr, log_noise)[0, 1],
          "corr(log SNR, log R0)", np.corrcoef(log_snr, electrical.baseline_R_ohm.to_numpy())[0, 1],
          "corr(log SNR, log rel)", np.corrcoef(log_snr, electrical.rel.to_numpy())[0, 1], flush=True)

    bins = fresh_folds(np.digitize(log_snr, np.quantile(log_snr, [0.25, 0.5, 0.75])))
    for column in electrical.columns:
        y = electrical[column].to_numpy()
        for name, X in feature_sets.items():
            pred = out_of_fold(X, y, bins, _BinnedRidge)
            rows.append({"control": f"log10 {column}", "features": name,
                         "spearman": spearmanr(y, pred).statistic,
                         "r2": 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()})
            print(rows[-1], flush=True)

    # Memorisation: with the image-level split the CV must never use, can images find their own sensor?
    l2, l3, l4 = embed(Patches(manifest), 64)
    keys = manifest.sensor + "|" + manifest.image_index.astype(str)
    order = keys.drop_duplicates().to_numpy()
    images = sensor_means(l3, keys, order)
    owner = np.array([k.split("|")[0] for k in order])
    images = (images - images.mean(0)) / (images.std(0) + 1e-9)
    distance = ((images[:, None] - images[None]) ** 2).sum(-1)
    np.fill_diagonal(distance, np.inf)
    nearest = distance.argmin(1)
    label = sensors.set_index("sensor").snr_class
    leaky_class = (label.reindex(owner).to_numpy() == label.reindex(owner[nearest]).to_numpy()).mean()
    same_sensor = (owner == owner[nearest]).mean()
    rows.append({"control": "nearest image is same sensor", "features": "rn50_patch_l3 image mean",
                 "balanced_accuracy": same_sensor, "chance": 1 / len(sensors)})
    rows.append({"control": "SNR class from nearest image (leaky, image-level)", "features": "rn50_patch_l3 image mean",
                 "balanced_accuracy": leaky_class, "chance": 0.24})
    print(rows[-2:], flush=True)

    # Permutation null for the best row of the feature table.
    def forest_accuracy(y):
        make = lambda: RandomForestClassifier(100, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
        return (out_of_fold(cached["rn50_patch_l3"], y, sensors.fold.to_numpy(), make) == y).mean()

    observed = forest_accuracy(sensors.snr_class.to_numpy())
    rng = np.random.default_rng(SEED)
    null = np.array([forest_accuracy(rng.permutation(sensors.snr_class.to_numpy())) for _ in range(200)])
    print(f"permutation: observed {observed:.3f}, null mean {null.mean():.3f}, 95th pct "
          f"{np.percentile(null, 95):.3f}, p {(1 + (null >= observed).sum()) / 201:.3f}", flush=True)
    rows.append({"control": "permutation null of rn50_patch_l3 forest", "features": "rn50_patch_l3",
                 "balanced_accuracy": observed, "chance": null.mean()})

    table = pd.DataFrame(rows)
    table.to_csv(OUT / "control_results.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
