"""Replicate sensors: how reproducible is SNR for one recipe, and what does that mean for prediction?

    python replicate_analysis.py

Four recipes were fabricated again (E:/ZnO_sensing_optimisation/Sensor-optimize-new-replicate). Their
responses go through compute_metrics.analyse_file unchanged; SEM images through the same 480x480
patching and fixed features as the main 500x dataset.
Output: cnn_results/explore/replicates/ and sem_replicate_dataset/.
"""
import re
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import chi2, f as f_dist

from build_sem_dataset import FIELD_TOLERANCE, FIELD_WIDTH_UM, IMAGE_SIZE, patch_grid, read_settings
from compute_metrics import analyse_file, read_signal
from explore_features import DATASET, Patches, embed, handcrafted

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None

HERE = Path(__file__).parent
SOURCE = Path(r"E:\ZnO_sensing_optimisation\Sensor-optimize-new-replicate")
STAGING = HERE / "replicate_signals"
SEM_OUT = HERE / "sem_replicate_dataset"
OUT = HERE / "cnn_results" / "explore" / "replicates"
COMMON_PPM = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)  # levels every protocol has
ELECTRICAL = ["baseline_R_ohm", "noise_std_ohm", "dR", "rel"]


def canonical(name):
    """0.2MZnO-5mA-60s(2nd-Test) -> 0.2MZnCl2-5mA-60s, the original files' naming."""
    m = re.match(r"([\d.]+)MZnO-(\d+(?:uA|mA))-(\d+)s", name)
    return f"{m[1]}MZnCl2-{m[2]}-{m[3]}s"


def response_files():
    """(label, test, path): the 2nd test of the 5 mA sensor is the one filed with the others."""
    files = [(canonical(p.stem), "replicate", p) for p in sorted((SOURCE / "Sensor Responses").glob("*.xlsx"))]
    files += [(canonical(p.stem), "replicate 1st test", p) for p in sorted(SOURCE.glob("*.xlsx"))]
    return files


def analyse(label, test, path):
    """analyse_file needs the original naming, so a renamed copy is staged first."""
    staged = STAGING / test.replace(" ", "_") / f"{label}.xlsx"
    staged.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, staged)
    meta, rows, notes = analyse_file(staged)
    rows = pd.DataFrame(rows)
    levels = len(rows) // 3
    rows["cycle"] = rows.response.sub(1) // levels + 1  # analyse_file assumes 10 levels per cycle
    rows["test"] = test
    df, _ = read_signal(staged)
    meta |= {"test": test, "source": str(path), "levels_per_cycle": levels,
             "sample_interval_s": float(np.median(np.diff(df.t))), "notes": " | ".join(notes)}
    return meta, rows


def summarise(rows):
    """Per-sensor medians over the shared ppm levels."""
    used = rows[rows.excluded_reason.fillna("").eq("") & rows.acetone_ppm.isin(COMMON_PPM)]
    used = used.assign(dR=used.peak_delta_R_ohm.abs(), rel=used.relative_response_peak_pct.abs())
    table = used.groupby(["file", "test"]).agg(snr=("SNR", "median"), responses=("SNR", "count"),
                                               **{c: (c, "median") for c in ELECTRICAL})
    for column in ["snr", *ELECTRICAL]:
        table[f"log_{column}"] = np.log10(table[column])
    cycles = used.groupby(["file", "test", "cycle"]).SNR.median().unstack()
    table["cycle_sd_log_snr"] = np.log10(cycles).std(axis=1, ddof=1)
    return table.reset_index()


def sample_intervals(files):
    return {path.stem: float(np.median(np.diff(read_signal(path)[0].t))) for path in files}


def export_images():
    """Replicate SEM images as 480x480 patches, banner removed, checked to be 500x."""
    if SEM_OUT.exists():
        shutil.rmtree(SEM_OUT)
    rows, images = [], []
    for folder in sorted((SOURCE / "SEM Images").iterdir()):
        m = re.match(r"([\d.]+)M-(\d+)uA-(\d+)s-500x", folder.name)
        current = int(m[2])
        label = f"{m[1]}MZnCl2-{current // 1000}mA-{m[3]}s" if current >= 1000 else f"{m[1]}MZnCl2-{current}uA-{m[3]}s"
        for index, path in enumerate(sorted(folder.glob("*.tiff")), 1):
            settings = read_settings(path)
            field = settings["pixel_nm"] * settings["width_px"] / 1000
            if abs(field / FIELD_WIDTH_UM - 1) > FIELD_TOLERANCE:
                raise ValueError(f"{path}: field of view {field:.0f} um, not 500x")
            with Image.open(path) as im:
                area = im.crop((0, 0, settings["width_px"], settings["banner_top_px"]))
                if settings["width_px"] > IMAGE_SIZE[0]:
                    area = area.reduce(settings["width_px"] // IMAGE_SIZE[0])
            if area.size != IMAGE_SIZE or area.mode != "L":
                raise ValueError(f"{path}: image area {area.size} {area.mode}")
            (SEM_OUT / label).mkdir(parents=True, exist_ok=True)
            images.append({"sensor": label, "image_index": index, "source": str(path),
                           "session": settings["acquired"][:10], "spot_size": settings["spot_size"]})
            for row, column in patch_grid():
                patch = SEM_OUT / label / f"{label}_{index:02d}_r{row}_c{column}.png"
                area.crop((column * 480, row * 480, column * 480 + 480, row * 480 + 480)).save(patch)
                rows.append({"sensor": label, "image_index": index, "patch": str(patch)})
    manifest = pd.DataFrame(rows)
    manifest.to_csv(SEM_OUT / "manifest.csv", index=False)
    pd.DataFrame(images).to_csv(SEM_OUT / "images.csv", index=False)
    return manifest, pd.DataFrame(images)


def image_similarity(manifest, sensors):
    """Where does each replicate's own-recipe original rank among the 71 originals, by image features?"""
    original = dict(np.load(HERE / "cnn_results" / "explore" / "sensor_features.npz"))
    l2, l3, l4 = embed(Patches(manifest), 64)
    texture = np.stack([handcrafted(p) for p in manifest.patch])[:, 7:]
    mean = lambda values: pd.DataFrame(values).groupby(manifest.sensor.to_numpy()).mean()
    replicate = {"rn50_patch_l2": mean(l2), "rn50_patch_l3": mean(l3), "rn50_patch_l4": mean(l4),
                 "handcrafted_no_intensity": mean(np.nan_to_num(texture, posinf=0, neginf=0))}
    rows = []
    for name, table in replicate.items():
        X = original[name]
        centre, scale = X.mean(0), X.std(0) + 1e-9
        U, S, Vt = np.linalg.svd((X - centre) / scale, full_matrices=False)
        project = lambda values: ((values - centre) / scale) @ Vt[:10].T
        Z = project(X)
        typical = np.median(np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))[np.triu_indices(len(Z), 1)])
        for sensor, values in table.iterrows():
            distance = np.sqrt(((Z - project(values.to_numpy())) ** 2).sum(1))
            own = int(np.flatnonzero(sensors.sensor.to_numpy() == sensor)[0])
            rank = int((distance < distance[own]).sum()) + 1
            nearest = sensors.sensor.iloc[int(distance.argmin())]
            rows.append({"features": name, "replicate": sensor, "rank_of_original_of_71": rank,
                         "distance_to_original_vs_typical": distance[own] / typical,
                         "nearest_original": nearest,
                         "nearest_snr": float(sensors.snr.iloc[int(distance.argmin())])})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    OUT.mkdir(parents=True, exist_ok=True)

    metas, rows = zip(*(analyse(*job) for job in response_files()))
    meta = pd.DataFrame(metas)
    replicate_rows = pd.concat(rows)
    replicate_rows.to_csv(OUT / "replicate_responses.csv", index=False)
    meta.to_csv(OUT / "replicate_files.csv", index=False)
    print(meta[["file", "test", "levels_per_cycle", "gas_locked", "plateau_sign_agreement", "direction",
                "sample_interval_s", "spikes_replaced", "dropouts", "masked_pct", "notes"]].to_string(), flush=True)

    original_rows = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="Responses").assign(test="original")
    gas_locked = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file").gas_locked
    originals = summarise(original_rows)
    originals["gas_locked"] = originals.file.map(gas_locked)
    replicates = summarise(replicate_rows)
    replicates["gas_locked"] = replicates.apply(
        lambda r: bool(meta.set_index(["file", "test"]).gas_locked[(r.file, r.test)]), axis=1)

    intervals = pd.Series(sample_intervals(sorted((HERE / "Sensor_Signals").glob("*.xlsx"))))
    print(f"original sample interval s: median {intervals.median():.2f}, range {intervals.min():.2f}-{intervals.max():.2f}; "
          f"corr(log interval, log noise/R0) {np.corrcoef(np.log10(intervals.reindex(originals.file)), originals.log_noise_std_ohm - originals.log_baseline_R_ohm)[0, 1]:.2f}",
          flush=True)

    columns = ["file", "test", "gas_locked", "snr", "baseline_R_ohm", "noise_std_ohm", "dR", "rel", "cycle_sd_log_snr"]
    pairs = pd.concat([originals[originals.file.isin(replicates.file)][columns], replicates[columns]]) \
        .sort_values(["file", "test"])
    pairs.to_csv(OUT / "replicate_pairs.csv", index=False)
    print(pairs.round(3).to_string(), flush=True)

    # Between-device scatter within a recipe, from the four original/replicate pairs.
    primary = replicates[replicates.test == "replicate"].set_index("file")
    base = originals.set_index("file").loc[primary.index]
    rows = []
    for column in ["snr", *ELECTRICAL]:
        d = primary[f"log_{column}"] - base[f"log_{column}"]
        sd_rep = np.sqrt((d ** 2).mean() / 2)
        lo, hi = np.sqrt(len(d) * sd_rep ** 2 / chi2.ppf([0.975, 0.025], len(d)))
        total = originals[f"log_{column}"].std()
        rows.append({"quantity": f"log10 {column}", "pairs": len(d),
                     **{f"diff_{k}": v for k, v in d.round(3).items()},
                     "replicate_sd": sd_rep, "replicate_sd_95ci": f"{lo:.2f}-{hi:.2f}",
                     "between_sensor_sd_all72": total,
                     "max_explainable_share": max(0.0, 1 - sd_rep ** 2 / total ** 2)})
    reproducibility = pd.DataFrame(rows)
    reproducibility.to_csv(OUT / "reproducibility.csv", index=False)
    print(reproducibility.round(3).to_string(), flush=True)

    # Test-retest of the same 5 mA device.
    retest = replicates[replicates.file == "0.2MZnCl2-5mA-60s"].set_index("test")
    print("5 mA test-retest, log10 SNR difference:",
          round(float(retest.log_snr["replicate"] - retest.log_snr["replicate 1st test"]), 3), flush=True)

    # Lack of fit: is the process model's residual larger than replicate (pure) error?
    from explore_process import load_sensors
    frame = load_sensors()
    X = np.column_stack([np.ones(len(frame)), *(np.log10(frame[c]) for c in ("ZnCl2_M", "current_uA", "time_s"))])
    y = originals.set_index("file").log_snr.reindex(frame.sensor).to_numpy()
    residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    for name, df_model in (("log-linear mains", len(frame) - 4), ("residual of categorical 2-way ANOVA", 30)):
        if df_model == 30:
            from explore_process import anova
            share = anova(frame.assign(log_snr=y), "log_snr", np.random.default_rng(0)).share_of_variance.iloc[-1]
            ms_model = share * ((y - y.mean()) ** 2).sum() / df_model
        else:
            ms_model = (residual ** 2).sum() / df_model
        ms_pure = reproducibility.replicate_sd.iloc[0] ** 2
        F = ms_model / ms_pure
        print(f"{name}: residual sd {np.sqrt(ms_model):.3f} vs replicate sd {np.sqrt(ms_pure):.3f}; "
              f"F({df_model},4) = {F:.2f}, p = {f_dist.sf(F, df_model, 4):.3f}", flush=True)

    manifest, images = export_images()
    print(images.groupby("sensor").agg(images=("image_index", "size"), session=("session", "first")), flush=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    similarity = image_similarity(manifest, sensors)
    similarity.to_csv(OUT / "image_similarity.csv", index=False)
    print(similarity.round(3).to_string())


if __name__ == "__main__":
    main()
