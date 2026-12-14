"""How much of sensor SNR is predictable, and from what? Sensor-level diagnostics on the 5 dataset folds.

    python explore_features.py

Part 1 measures the ceiling set by label repeatability, part 2 what process settings alone predict,
part 3 what low-capacity models on fixed image features predict. Output: cnn_results/explore/.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.models as tvm
from joblib import Parallel, delayed
from PIL import Image
from scipy.stats import kurtosis, skew, spearmanr
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
DATASET = HERE / "sem_500x_dataset"
OUT = HERE / "cnn_results" / "explore"
METRICS = HERE / "sensor_metrics.xlsx"
SNR_CLASS_EDGES = (3, 10, 20, 50)
SEED = 42
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def snr_to_class(snr):
    return np.searchsorted(SNR_CLASS_EDGES, np.floor(np.asarray(snr) + 0.5), side="left")


def label_ceiling(sensors):
    """Repeatability of the labels: does one measurement cycle predict another on the same sensor?"""
    responses = pd.read_excel(METRICS, sheet_name="Responses")
    usable = responses[responses.excluded_reason.isna()]
    cycles = usable.groupby(["file", "cycle"]).SNR.median().unstack().reindex(sensors.sensor)
    locked = sensors.set_index("sensor").gas_locked.reindex(cycles.index).to_numpy()
    log_cycles = np.log10(cycles.clip(lower=0.1))

    def classes(values):
        found = snr_to_class(values)
        found[~locked] = 0
        return found

    rows = []
    for held_out in cycles.columns:
        others = cycles.drop(columns=held_out).median(axis=1).to_numpy()
        this = cycles[held_out].to_numpy()
        keep = np.isfinite(others) & np.isfinite(this)
        rows.append({"held_out_cycle": held_out,
                     "class_agreement": (classes(others)[keep] == classes(this)[keep]).mean(),
                     "within_one": (np.abs(classes(others)[keep] - classes(this)[keep]) <= 1).mean(),
                     "spearman": spearmanr(others[keep], this[keep]).statistic})
    leave_one_out = pd.DataFrame(rows)

    # Re-measurement simulation: sampling error of a 3-cycle label from the between-cycle scatter.
    rng = np.random.default_rng(SEED)
    error = (log_cycles.std(axis=1, ddof=1) / np.sqrt(log_cycles.notna().sum(axis=1))).fillna(0).to_numpy()
    base = sensors.set_index("sensor").snr.reindex(cycles.index).to_numpy()
    true_class = sensors.set_index("sensor").snr_class.reindex(cycles.index).to_numpy()
    agreement = []
    for _ in range(2000):
        redraw = classes(10 ** (np.log10(base) + rng.normal(0, 1, len(base)) * error))
        agreement.append((redraw == true_class).mean())
    return leave_one_out, float(np.mean(agreement)), float(np.nanmedian(log_cycles.std(axis=1, ddof=1)))


def score(sensors, pred_class, pred_log):
    y, log_y = sensors.snr_class.to_numpy(), sensors.log10_snr.to_numpy()
    out = {"accuracy": (y == pred_class).mean(), "balanced_accuracy": balanced_accuracy_score(y, pred_class),
           "macro_f1": f1_score(y, pred_class, average="macro", zero_division=0),
           "within_one": (np.abs(y - pred_class) <= 1).mean()}
    if pred_log is not None:
        out |= {"spearman": spearmanr(log_y, pred_log).statistic, "r2_log10": r2_score(log_y, pred_log),
                "mae_log10": mean_absolute_error(log_y, pred_log),
                "acc_from_regressor": (y == snr_to_class(10 ** pred_log)).mean()}
    return out


def cross_validate(X, sensors, classifier, regressor):
    """Out-of-fold predictions over the dataset's folds. Each estimator tunes itself on training folds."""
    pred_class = np.zeros(len(sensors), int)
    pred_log = np.zeros(len(sensors))
    y, log_y, folds = sensors.snr_class.to_numpy(), sensors.log10_snr.to_numpy(), sensors.fold.to_numpy()
    for fold in np.unique(folds):
        train, test = folds != fold, folds == fold
        pred_class[test] = classifier().fit(X[train], y[train]).predict(X[test])
        pred_log[test] = regressor().fit(X[train], log_y[train]).predict(X[test])
    return pred_class, pred_log


INNER = StratifiedKFold(4, shuffle=True, random_state=SEED)
PCA_GRID = [5, 10, 20]


def tuned_logistic():
    pipeline = make_pipeline(StandardScaler(), PCA(random_state=SEED),
                             LogisticRegression(class_weight="balanced", max_iter=2000))
    return GridSearchCV(pipeline, {"pca__n_components": PCA_GRID, "logisticregression__C": [0.01, 0.1, 1]},
                        cv=INNER, scoring="balanced_accuracy")


class _BinnedRidge:
    """Ridge tuned on the training folds; the inner split is stratified on SNR quartile."""

    def fit(self, X, y):
        pipeline = make_pipeline(StandardScaler(), PCA(random_state=SEED), Ridge())
        bins = np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75]))
        self.search = GridSearchCV(pipeline, {"pca__n_components": PCA_GRID, "ridge__alpha": [1, 10, 100, 1000]},
                                   cv=list(INNER.split(X, bins)), scoring="neg_mean_absolute_error")
        self.search.fit(X, y)
        return self

    def predict(self, X):
        return self.search.predict(X)


def process_features(sensors):
    log_values = np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())
    onehot = OneHotEncoder(sparse_output=False).fit_transform(sensors[["ZnCl2_M", "current_uA", "time_s"]])
    return log_values, onehot


def handcrafted(path):
    """Intensity, LBP, GLCM and radial-spectrum descriptors of one patch at 1x and 4x downsampling."""
    with Image.open(path) as im:
        coarse = np.asarray(im.reduce(4), dtype=np.uint8)
        fine = np.asarray(im, dtype=np.uint8)
    values = fine.ravel().astype(np.float32)
    out = [values.mean(), values.std(), skew(values), kurtosis(values), *np.percentile(values, [5, 50, 95])]
    for image in (fine, coarse):
        lbp = local_binary_pattern(image, 8, 1, method="uniform")
        out += list(np.bincount(lbp.astype(int).ravel(), minlength=10) / lbp.size)
        glcm = graycomatrix((image // 8).astype(np.uint8), [1, 4], [0, np.pi / 2], levels=32, symmetric=True,
                            normed=True)
        for prop in ("contrast", "homogeneity", "energy", "correlation"):
            out += list(graycoprops(glcm, prop).ravel())
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(image - image.mean()))) ** 2
        ys, xs = np.indices(spectrum.shape)
        radius = np.hypot(ys - image.shape[0] / 2, xs - image.shape[1] / 2)
        edges = np.geomspace(1, image.shape[0] / 2, 13)
        power = np.histogram(radius, edges, weights=spectrum)[0]
        out += list(np.log10(power / power.sum() + 1e-12))
    return np.asarray(out, dtype=np.float32)


class Patches(Dataset):
    def __init__(self, manifest):
        self.paths = [DATASET / p for p in manifest.patch]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as im:
            return torch.from_numpy(np.array(im, dtype=np.uint8)).float().unsqueeze(0) / 255


class WholeImages(Dataset):
    """Each SEM image rebuilt from its patches and reduced to 1200x750, whole field of view."""

    def __init__(self, manifest):
        self.groups = [g for _, g in manifest.groupby(["sensor", "image_index"], sort=False)]

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        canvas = Image.new("L", (3840, 2400))
        for row in self.groups[index].itertuples():
            with Image.open(DATASET / row.patch) as im:
                canvas.paste(im, (row.patch_col * 480, row.patch_row * 480))
        image = canvas.resize((1200, 750), Image.BOX)
        return torch.from_numpy(np.array(image, dtype=np.uint8)).float().unsqueeze(0) / 255


def resnet_features(batch, model):
    """Spatially averaged activations of ResNet-50 layers 2, 3 and 4."""
    x = model.maxpool(model.relu(model.bn1(model.conv1(batch))))
    x = model.layer1(x)
    l2 = model.layer2(x)
    l3 = model.layer3(l2)
    l4 = model.layer4(l3)
    return [f.mean((2, 3)) for f in (l2, l3, l4)]


@torch.no_grad()
def embed(dataset, batch_size):
    model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2).cuda().eval()
    mean, std = IMAGENET_MEAN.cuda(), IMAGENET_STD.cuda()
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=8)
    parts = [[], [], []]
    for batch in loader:
        batch = (batch.cuda().repeat(1, 3, 1, 1) - mean) / std
        with torch.autocast("cuda"):
            for store, features in zip(parts, resnet_features(batch, model)):
                store.append(features.float().cpu())
    return [torch.cat(p).numpy() for p in parts]


def sensor_means(features, groups, order):
    return pd.DataFrame(features).groupby(np.asarray(groups)).mean().reindex(order).to_numpy()


def build_features(manifest, order):
    cache = OUT / "sensor_features.npz"
    if cache.exists():
        return dict(np.load(cache))

    paths = [DATASET / p for p in manifest.patch]
    crafted = np.stack(Parallel(n_jobs=12, batch_size=32)(delayed(handcrafted)(p) for p in paths))
    print("handcrafted done", crafted.shape, flush=True)
    crafted = np.nan_to_num(crafted, posinf=0, neginf=0)
    features = {"handcrafted_all": sensor_means(crafted, manifest.sensor, order),
                "handcrafted_no_intensity": sensor_means(crafted[:, 7:], manifest.sensor, order)}

    l2, l3, l4 = embed(Patches(manifest), 64)
    print("patch embeddings done", flush=True)
    features |= {f"rn50_patch_{name}": sensor_means(values, manifest.sensor, order)
                 for name, values in (("l2", l2), ("l3", l3), ("l4", l4))}

    whole = WholeImages(manifest)
    l2, l3, l4 = embed(whole, 16)
    owners = [g.sensor.iloc[0] for g in whole.groups]
    features |= {f"rn50_whole_{name}": sensor_means(values, owners, order)
                 for name, values in (("l2", l2), ("l3", l3), ("l4", l4))}
    np.savez(cache, **features)
    return features


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    manifest = pd.read_csv(DATASET / "manifest.csv")

    leave_one_out, stability, cycle_sd = label_ceiling(sensors)
    print(leave_one_out.round(3).to_string())
    print(f"between-cycle sd of log10 SNR (median) {cycle_sd:.3f}; "
          f"simulated class stability of a 3-cycle label {stability:.3f}", flush=True)
    leave_one_out.to_csv(OUT / "label_ceiling.csv", index=False)

    results = []
    majority = np.full(len(sensors), sensors.snr_class.mode().iloc[0])
    median = np.full(len(sensors), sensors.log10_snr.median())
    results.append({"model": "majority/median (in-sample)", **score(sensors, majority, median)})

    log_values, onehot = process_features(sensors)
    forest_c = lambda: RandomForestClassifier(500, min_samples_leaf=2, class_weight="balanced", random_state=SEED)
    forest_r = lambda: RandomForestRegressor(500, min_samples_leaf=2, random_state=SEED)
    linear_c = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000))
    linear_r = lambda: make_pipeline(StandardScaler(), Ridge(alpha=3))
    for name, X, c, r in (("process log, forest", log_values, forest_c, forest_r),
                          ("process one-hot, forest", onehot, forest_c, forest_r),
                          ("process one-hot, linear", onehot, linear_c, linear_r)):
        results.append({"model": name, **score(sensors, *cross_validate(X, sensors, c, r))})
        print(results[-1], flush=True)

    features = build_features(manifest, sensors.sensor.to_numpy())
    for name, X in features.items():
        results.append({"model": f"{name}, PCA+logistic/ridge",
                         **score(sensors, *cross_validate(X, sensors, tuned_logistic, _BinnedRidge))})
        print(results[-1], flush=True)
        results.append({"model": f"{name}, forest",
                         **score(sensors, *cross_validate(X, sensors, forest_c, forest_r))})
        print(results[-1], flush=True)

    table = pd.DataFrame(results)
    table.to_csv(OUT / "feature_results.csv", index=False)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
