"""Build the labelled 500x SEM dataset used by sem_dataset.py.

Run after compute_metrics.py:  python build_sem_dataset.py
Output: sem_500x_dataset/ with patches/, manifest.csv, sensors.csv and excluded.csv.
"""
import re
import shutil
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from compute_metrics import OUTPUT as METRICS

SOURCE = Path(r"E:\ZnO_sensing_optimisation\SEM_image\500x")
DATASET = Path(__file__).parent / "sem_500x_dataset"

FIELD_WIDTH_UM = 1036    # horizontal field of view at 500x
FIELD_TOLERANCE = 0.02   # calibration varies by about 1% between sessions
IMAGE_SIZE = (3840, 2400)  # width, height of the image area, with the banner removed
PATCH_SIZE = 480           # divides the image area exactly: 8 x 5 patches, nothing left over
SNR_CLASS_EDGES = (3, 10, 20, 50)  # upper limits on rounded SNR, inclusive; above the last is the top
SNR_CLASS_NAMES = ("below_LOD", "below_LOQ", "above_LOQ", "good", "ultra_good")
N_FOLDS = 5
SEED = 42
TIFF_XML_TAG = 34683
# Judged by eye from the signal plots (2026-11-03): no usable response and recovery. Kept as below_LOD.
# Plots are in failed_sensor_plots/.
# 0.01MZnCl2-250uA-10s removed 2026-11-11 (user moved it out of failed_sensor_plots/); now working.
FAILED_SENSORS = {
    "0.01MZnCl2-100uA-60s", "0.01MZnCl2-1mA-10s", "0.01MZnCl2-3mA-30s",
    "0.05MZnCl2-100uA-10s", "0.05MZnCl2-250uA-10s", "0.05MZnCl2-3mA-10s", "0.05MZnCl2-3mA-60s",
    "0.05MZnCl2-500uA-10s", "0.05MZnCl2-5mA-60s", "0.1MZnCl2-1mA-10s", "0.1MZnCl2-1mA-30s",
    "0.1MZnCl2-250uA-10s", "0.1MZnCl2-3mA-30s", "0.1MZnCl2-3mA-60s", "0.1MZnCl2-500uA-10s",
    "0.1MZnCl2-500uA-60s", "0.2MZnCl2-1mA-30s", "0.2MZnCl2-1mA-60s", "0.2MZnCl2-250uA-10s",
    "0.2MZnCl2-500uA-10s",
}
# Judged by eye (2026-11-03): high response, low noise. Plots are in good_sensor_plots/.
# 0.05MZnCl2-500uA-30s removed 2026-11-11: noise high compared with the other good sensors.
# 0.2MZnCl2-500uA-60s added 2026-11-11 (user moved it into good_sensor_plots/).
GOOD_SENSORS = {
    "0.05MZnCl2-1mA-30s", "0.05MZnCl2-1mA-60s", "0.05MZnCl2-250uA-60s", "0.05MZnCl2-3mA-30s",
    "0.05MZnCl2-5mA-30s", "0.1MZnCl2-100uA-30s", "0.1MZnCl2-100uA-60s",
    "0.1MZnCl2-1mA-60s", "0.1MZnCl2-250uA-60s", "0.1MZnCl2-5mA-10s", "0.2MZnCl2-100uA-10s",
    "0.2MZnCl2-100uA-30s", "0.2MZnCl2-1mA-10s", "0.2MZnCl2-250uA-60s", "0.2MZnCl2-3mA-10s",
    "0.2MZnCl2-3mA-30s", "0.2MZnCl2-500uA-60s", "0.2MZnCl2-5mA-60s",
}
TIER_NAMES = ("failed", "working", "good")

Image.MAX_IMAGE_PIXELS = None


def read_settings(path):
    """Scope settings stored in a Phenom TIFF's embedded XML."""
    with Image.open(path) as im:
        xml = im.tag_v2[TIFF_XML_TAG]
        width = im.size[0]
    xml = re.sub(r'\s(xmlns|xsi)(:\w+)?="[^"]+"', "", xml)
    root = ET.fromstring(xml)
    return {
        "width_px": width,
        "banner_top_px": int(root.findtext("cropHint/bottom")),
        "pixel_nm": float(root.findtext("pixelWidth")),
        "microscope_label": root.findtext("databarLabel"),
        "acquired": root.findtext("time"),
        "spot_size": float(root.findtext("acquisition/scan/spotSize")),
        "stage_x_mm": float(root.findtext("samplePosition/x")) * 1000,
        "stage_y_mm": float(root.findtext("samplePosition/y")) * 1000,
    }


def parse_key(text):
    """(ZnCl2 M, current uA, time s) from any of the naming styles in use."""
    m = re.search(r"(\d*\.\d+)M", text)
    current = re.search(r"(\d+)(uA|mA)", text)
    time = re.search(r"-(\d+)[sS]", text)
    return float(m[1]), int(current[1]) * (1000 if current[2] == "mA" else 1), int(time[1])


def survey():
    """One row per source TIFF, with the reason it is excluded if it is."""
    rows = []
    for path in sorted(SOURCE.rglob("*.tiff")):
        settings = read_settings(path)
        folder = parse_key(path.parent.name)
        field_um = settings["pixel_nm"] * settings["width_px"] / 1000

        reason = ""
        if parse_key(path.stem) != folder:
            reason = "file belongs to another sensor (misfiled duplicate)"
        elif abs(field_um / FIELD_WIDTH_UM - 1) > FIELD_TOLERANCE:
            reason = f"not 500x: field of view is {field_um:.0f} um, not {FIELD_WIDTH_UM} um"

        rows.append({
            "source_path": str(path),
            "ZnCl2_M": folder[0],
            "current_uA": folder[1],
            "time_s": folder[2],
            "session": settings["acquired"][:10],
            # Stage position shows these images belong to their folder; the label was left unchanged.
            "stale_microscope_label": parse_key(settings["microscope_label"]) != folder,
            "excluded_reason": reason,
            **settings,
        })
    return pd.DataFrame(rows)


def load_labels():
    """Per-sensor SNR and quality flags from the metrics workbook."""
    summary = pd.read_excel(METRICS, sheet_name="File summary")
    responses = pd.read_excel(METRICS, sheet_name="Responses")
    usable = responses[responses.excluded_reason.isna()]
    labels = summary[["file", "ZnCl2_M", "current_uA", "time_s", "median_SNR", "gas_locked",
                      "responses_used"]].rename(columns={"file": "sensor", "median_SNR": "snr"})
    labels["snr_mean"] = labels.sensor.map(usable.groupby("file").SNR.mean())
    labels["log10_snr"] = np.log10(labels.snr)
    labels["snr_rounded"] = np.floor(labels.snr + 0.5).astype(int)  # half up, not to the nearest even
    labels["snr_class"] = np.searchsorted(SNR_CLASS_EDGES, labels.snr_rounded, side="left")
    labels.loc[~labels.gas_locked, "snr_class"] = 0  # no gas-locked response counts as below the LOD
    labels["failed"] = labels.sensor.isin(FAILED_SENSORS)
    if labels.failed.sum() != len(FAILED_SENSORS):
        raise ValueError("a failed sensor is missing from the metrics workbook")
    labels.loc[labels.failed, "snr_class"] = 0
    labels["class_name"] = labels.snr_class.map(dict(enumerate(SNR_CLASS_NAMES)))
    labels["good"] = labels.sensor.isin(GOOD_SENSORS)
    if labels.good.sum() != len(GOOD_SENSORS) or (labels.good & labels.failed).any():
        raise ValueError("a good sensor is missing from the metrics workbook or also listed as failed")
    labels["tier"] = np.where(labels.failed, 0, np.where(labels.good, 2, 1))
    labels["tier_name"] = labels.tier.map(dict(enumerate(TIER_NAMES)))
    return labels


def assign_folds(sensors):
    """Stratify on tier: deal each tier up its SNR ranking, a block of N_FOLDS at a time."""
    rng = np.random.default_rng(SEED)
    folds = pd.Series(-1, index=sensors.index)
    sizes = np.zeros(N_FOLDS, int)
    for _, group in sensors.groupby("tier"):
        ranked = group.sort_values("snr").index.to_numpy()
        for start in range(0, len(ranked), N_FOLDS):
            block = ranked[start:start + N_FOLDS]
            order = rng.permutation(N_FOLDS)
            order = order[np.argsort(sizes[order], kind="stable")]  # part blocks fill the smallest folds
            folds[block] = order[:len(block)]
            sizes[order[:len(block)]] += 1
    return folds


def patch_grid():
    """(row, column) of each patch in an image, reading order."""
    columns, rows = (side // PATCH_SIZE for side in IMAGE_SIZE)
    return [(row, column) for row in range(rows) for column in range(columns)]


def patch_path(sensor, image_index, row, column):
    return f"patches/{sensor}/{sensor}_{image_index:02d}_r{row}_c{column}.png"


def export_patches(job):
    """Save an image's patches. Only the image area is used: the banner shows the sample name."""
    source, sensor, image_index, banner_top, width = job
    (DATASET / "patches" / sensor).mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        area = im.crop((0, 0, width, banner_top))
        if width > IMAGE_SIZE[0]:
            area = area.reduce(width // IMAGE_SIZE[0])  # same field, sampled twice as finely
    if area.size != IMAGE_SIZE:
        raise ValueError(f"{source}: image area is {area.size}, expected {IMAGE_SIZE}")
    for row, column in patch_grid():
        left, top = column * PATCH_SIZE, row * PATCH_SIZE
        patch = area.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
        patch.save(DATASET / patch_path(sensor, image_index, row, column))


def main():
    images = survey()
    labels = load_labels()
    images = images.merge(labels, on=["ZnCl2_M", "current_uA", "time_s"], validate="many_to_one")

    kept = images[images.excluded_reason == ""].copy()
    excluded = images[images.excluded_reason != ""]

    sensors = kept.groupby("sensor").agg(n_images=("sensor", "size"), sessions=("session", "nunique"))
    sensors = labels.merge(sensors, on="sensor")
    sensors["fold"] = assign_folds(sensors)

    kept = kept.merge(sensors[["sensor", "fold"]], on="sensor")
    kept["image_index"] = kept.groupby("sensor").cumcount() + 1

    if DATASET.exists():
        shutil.rmtree(DATASET)
    DATASET.mkdir()
    jobs = list(zip(kept.source_path, kept.sensor, kept.image_index, kept.banner_top_px, kept.width_px))
    with ProcessPoolExecutor() as pool:
        list(pool.map(export_patches, jobs, chunksize=4))

    grid = pd.DataFrame(patch_grid(), columns=["patch_row", "patch_col"])
    patches = kept.merge(grid, how="cross")
    patches["patch"] = [patch_path(*key) for key in
                        zip(patches.sensor, patches.image_index, patches.patch_row, patches.patch_col)]
    columns = ["patch", "sensor", "image_index", "patch_row", "patch_col", "fold", "snr_class",
               "class_name", "snr", "snr_rounded", "log10_snr", "snr_mean", "gas_locked", "failed", "good", "tier", "tier_name", "ZnCl2_M", "current_uA",
               "time_s", "session", "spot_size", "pixel_nm", "stale_microscope_label", "stage_x_mm",
               "stage_y_mm", "source_path"]
    patches[columns].to_csv(DATASET / "manifest.csv", index=False)
    sensors.to_csv(DATASET / "sensors.csv", index=False)
    excluded[["source_path", "sensor", "excluded_reason"]].to_csv(DATASET / "excluded.csv", index=False)
    print(f"{len(patches)} patches from {len(kept)} images of {len(sensors)} sensors -> {DATASET}; "
          f"{len(excluded)} images excluded")


if __name__ == "__main__":
    main()
