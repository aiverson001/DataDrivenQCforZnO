"""Does magnification change how well SEM predicts SNR? Paired test on the 10 sensors imaged at
500x, 2500x, 10000x and 20000x.

    python explore_magnification.py

Patches go to sem_highmag_dataset/ (480x480, banner removed). Scores use leave-one-sensor-out ridge on
log10 SNR with settings fixed in advance, and permutation nulls over all feature/magnification cells.
Output: cnn_results/explore/magnification_*.csv.
"""
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from build_sem_dataset import IMAGE_SIZE, parse_key, patch_grid, read_settings
from explore_features import DATASET, OUT, SEED, Patches, embed, handcrafted

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
SOURCE = Path(r"E:\ZnO_sensing_optimisation\SEM_temp")
HIGHMAG = HERE / "sem_highmag_dataset"
MAGNIFICATIONS = ("500x", "2500x", "10000x", "20000x")
FIELD_UM = {"2500x": 207.2, "10000x": 51.8, "20000x": 25.9}
N_COMPONENTS = 3
RIDGE_ALPHA = 1.0
PERMUTATIONS = 5000
HANDCRAFTED_TEXTURE_START = 7  # the first 7 are intensity statistics


def export_image(source, sensor, mag, image_index, banner_top):
    """Write one TIFF's 40 patches and return their manifest rows."""
    folder = HIGHMAG / "patches" / mag / sensor
    folder.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        if im.mode != "L":
            raise ValueError(f"{source}: mode {im.mode}, expected L")
        area = im.crop((0, 0, IMAGE_SIZE[0], banner_top))
    if area.size != IMAGE_SIZE:
        raise ValueError(f"{source}: image area is {area.size}, expected {IMAGE_SIZE}")
    rows = []
    for row, column in patch_grid():
        left, top = column * 480, row * 480
        path = folder / f"{sensor}_{mag}_{image_index:02d}_r{row}_c{column}.png"
        area.crop((left, top, left + 480, top + 480)).save(path)
        rows.append({"mag": mag, "sensor": sensor, "image": f"{mag}|{sensor}|{image_index}", "patch": str(path)})
    return rows


def build_manifest(sensors):
    """Patches of all four magnifications for the sensors imaged at every one of them."""
    cached = HIGHMAG / "manifest.csv"
    if cached.exists():
        return pd.read_csv(cached)
    keys = {(r.ZnCl2_M, r.current_uA, r.time_s): r.sensor for r in sensors.itertuples()}
    jobs = []
    for mag, field in FIELD_UM.items():
        for folder in sorted(p for p in (SOURCE / mag).iterdir() if p.is_dir()):
            sensor = keys[parse_key(folder.name)]
            for index, path in enumerate(sorted(folder.glob("*.tiff")), 1):
                settings = read_settings(path)
                measured = settings["pixel_nm"] * settings["width_px"] / 1000
                if abs(measured / field - 1) > 0.02:
                    raise ValueError(f"{path}: field of view {measured:.1f} um, expected {field}")
                jobs.append((path, sensor, mag, index, settings["banner_top_px"]))
    rows = Parallel(n_jobs=12)(delayed(export_image)(*job) for job in jobs)
    high = pd.DataFrame([row for image in rows for row in image])

    base = pd.read_csv(DATASET / "manifest.csv")
    base = base[base.sensor.isin(high.sensor.unique())]
    base = pd.DataFrame({"mag": "500x", "sensor": base.sensor,
                         "image": "500x|" + base.sensor + "|" + base.image_index.astype(str),
                         "patch": [str(DATASET / p) for p in base.patch]})
    manifest = pd.concat([base, high], ignore_index=True)
    manifest.to_csv(cached, index=False)
    return manifest


def image_features(manifest):
    """Features per image: ResNet-50 layer averages and texture descriptors."""
    cache = OUT / "magnification_features.npz"
    order = manifest.image.drop_duplicates().to_numpy()
    if cache.exists():
        return order, dict(np.load(cache))
    l2, l3, l4 = embed(Patches(manifest), 64)
    crafted = np.stack(Parallel(n_jobs=12, batch_size=32)(delayed(handcrafted)(p) for p in manifest.patch))
    crafted = np.nan_to_num(crafted, posinf=0, neginf=0)[:, HANDCRAFTED_TEXTURE_START:]
    mean = lambda values: pd.DataFrame(values).groupby(manifest.image.to_numpy()).mean().reindex(order).to_numpy()
    features = {"rn50_l2": mean(l2), "rn50_l3": mean(l3), "rn50_l4": mean(l4), "texture": mean(crafted)}
    np.savez(cache, **features)
    return order, features


def loso_hat(X):
    """Matrix H with leave-one-sensor-out predictions = H y, for PCA + ridge fitted without each sensor."""
    n = len(X)
    H = np.zeros((n, n))
    for held in range(n):
        keep = np.arange(n) != held
        centre, scale = X[keep].mean(0), X[keep].std(0) + 1e-9
        train, test = (X[keep] - centre) / scale, (X[held] - centre) / scale
        U, S, Vt = np.linalg.svd(train, full_matrices=False)
        k = min(N_COMPONENTS, X.shape[1])
        Z = U[:, :k] * np.sqrt(n - 2)  # whitened components
        z = test @ Vt[:k].T / S[:k] * np.sqrt(n - 2)
        weights = z @ np.linalg.solve(Z.T @ Z + RIDGE_ALPHA * np.eye(k), Z.T)
        H[held, keep] = weights - weights.mean() + 1 / (n - 1)
    return H


def spearman_rows(a, b):
    """Spearman between each row of a and the matching row of b."""
    ra, rb = rankdata(a, axis=1), rankdata(b, axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))


def separability(values, owners):
    """Share of image-level variance between groups, on 10 standardised components."""
    x = (values - values.mean(0)) / (values.std(0) + 1e-9)
    U, S, _ = np.linalg.svd(x, full_matrices=False)
    z = U[:, :10] * S[:10]
    total = (z ** 2).sum()
    between = sum(len(z[owners == g]) * (z[owners == g].mean(0) ** 2).sum() for g in np.unique(owners))
    return between / total


def nearest_same(values, owners):
    x = (values - values.mean(0)) / (values.std(0) + 1e-9)
    distance = ((x[:, None] - x[None]) ** 2).sum(-1)
    np.fill_diagonal(distance, np.inf)
    return (owners == owners[distance.argmin(1)]).mean()


def main():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    manifest = build_manifest(sensors)
    print(manifest.groupby("mag").agg(sensors=("sensor", "nunique"), images=("image", "nunique"),
                                      patches=("patch", "size")), flush=True)
    order, features = image_features(manifest)
    images = pd.DataFrame({"image": order})
    images[["mag", "sensor", "index"]] = images.image.str.split("|", expand=True)

    panel = sensors[sensors.sensor.isin(images.sensor)].sort_values("log10_snr").reset_index(drop=True)
    y = panel.log10_snr.to_numpy()
    rng = np.random.default_rng(SEED)
    permuted = np.stack([rng.permutation(y) for _ in range(PERMUTATIONS)])

    rows, null_cells, separation = [], [], []
    for mag in MAGNIFICATIONS:
        at_mag = images.mag.to_numpy() == mag
        owners = images.sensor.to_numpy()[at_mag]
        day_of = np.array([s.split("MZnCl2")[0] in ("0.01", "0.05") for s in owners])
        for name, values in features.items():
            per_image = values[at_mag]
            X = pd.DataFrame(per_image).groupby(owners).mean().reindex(panel.sensor).to_numpy()
            H = loso_hat(X)
            pred = H @ y
            rho = spearman_rows(y[None], pred[None])[0]
            null = spearman_rows(permuted, permuted @ H.T)
            null_cells.append(null)
            rows.append({"mag": mag, "features": name, "spearman": rho, "p": (1 + (null >= rho).sum()) / (PERMUTATIONS + 1),
                         "mae_log10": np.abs(pred - y).mean(),
                         "baseline_mae_log10": np.abs((y.sum() - y) / (len(y) - 1) - y).mean(),
                         "auc_snr_gt_10": roc_auc_score(panel.snr_rounded > 10, pred),
                         "auc_snr_gt_20": roc_auc_score(panel.snr_rounded > 20, pred)})
            separation.append({"mag": mag, "features": name, "images": len(per_image),
                               "nearest_image_same_sensor": nearest_same(per_image, owners),
                               "variance_between_sensors": separability(per_image, owners),
                               "variance_chance": (len(panel) - 1) / (len(per_image) - 1)})

    family_max = np.max(null_cells, axis=0)
    table = pd.DataFrame(rows)
    table["p_family"] = [(1 + (family_max >= r).sum()) / (PERMUTATIONS + 1) for r in table.spearman]
    table.to_csv(OUT / "magnification_results.csv", index=False)
    print(table.round(3).to_string(), flush=True)
    print(pd.DataFrame(separation).round(3).to_string(), flush=True)
    pd.DataFrame(separation).to_csv(OUT / "magnification_separability.csv", index=False)

    # Single interpretable descriptors, each magnification corrected over all its descriptors.
    single = []
    for mag in MAGNIFICATIONS:
        at_mag = images.mag.to_numpy() == mag
        owners = images.sensor.to_numpy()[at_mag]
        X = pd.DataFrame(features["texture"][at_mag]).groupby(owners).mean().reindex(panel.sensor).to_numpy()
        X = X[:, X.std(0) > 0].T
        observed = np.abs(spearman_rows(X, np.tile(y, (len(X), 1))))
        maxima = [np.abs(spearman_rows(X, np.tile(p, (len(X), 1)))).max() for p in permuted[:2000]]
        single.append({"mag": mag, "descriptors": len(X), "max_abs_spearman": observed.max(),
                       "p_corrected": (1 + (np.array(maxima) >= observed.max()).sum()) / 2001})
    print(pd.DataFrame(single).round(3).to_string())
    pd.DataFrame(single).to_csv(OUT / "magnification_single_descriptors.csv", index=False)


if __name__ == "__main__":
    main()
