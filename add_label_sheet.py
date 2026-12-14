"""Add a "Labels" sheet to sensor_metrics.xlsx: one row per sensor with its visual grade and metrics.

    python add_label_sheet.py   (after compute_metrics.py; rerun it after compute_metrics.py, which rewrites the workbook)

Grade (failed / working / good) and SNR class come from build_sem_dataset.load_labels, so they match the
SEM dataset and the manuscript. Failure type (over / under deposition) comes from the subfolders of
failed_sensor_plots/. Response metrics are medians over usable responses (excluded_reason empty).
Other sheets are left untouched; an existing Labels sheet is replaced.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

from build_sem_dataset import DATASET, METRICS, load_labels

HERE = Path(__file__).parent
SHEET = "Labels"
ULTRA_GOOD_RR90_PCT = -15  # good sensors whose median RR90 is below this (stronger fall in R) are ultra_good
README_ROWS = [
    (SHEET, "One row per sensor (72): visual grade (failed / working / good / ultra_good), failure type and "
            "metrics. Written by add_label_sheet.py."),
    ("  grade", "Visual check of the signal plots (2026-11-03, revised 2026-11-11). failed: no usable response "
                "and recovery; good: high response, low noise; working: the rest. ultra_good (2026-11-12): a good "
                f"sensor with median_RR90_pct < {ULTRA_GOOD_RR90_PCT}. Not used by the models, whose tier "
                "still treats ultra_good as good."),
    ("  failure_type", "Failed sensors only: over- or under-deposition, from the SEM images "
                       "(failed_sensor_plots/overdeposition, /underdeposition)."),
    ("  snr_class", "From rounded median SNR: <=3 below_LOD, <=10 below_LOQ, <=20 above_LOQ, <=50 good, "
                    "above ultra_good; failed or not gas-locked sensors are below_LOD."),
    ("  median_RR90_pct / median_RR_peak_pct", "Median relative response over usable responses (all ppm levels)."),
    ("  median_relative_noise_pct", "noise_std_ohm / baseline_R_ohm x 100 per response, median over usable "
                                    "responses."),
    ("  sem_images", "500x SEM images in the SEM dataset (0: no valid 500x image)."),
]


def failure_types():
    out = {}
    for kind in ("overdeposition", "underdeposition"):
        for path in (HERE / "failed_sensor_plots" / kind).iterdir():
            out[path.stem.split("_")[0] if path.is_file() else path.name] = kind.replace("deposition", "")
    return out


def build():
    labels = load_labels()
    summary = pd.read_excel(METRICS, sheet_name="File summary").set_index("file")
    responses = pd.read_excel(METRICS, sheet_name="Responses")
    responses["relative_noise_pct"] = responses.noise_std_ohm / responses.baseline_R_ohm * 100
    usable = responses[responses.excluded_reason.isna()].groupby("file")
    sem = pd.read_csv(DATASET / "sensors.csv").set_index("sensor")

    types = failure_types()
    labels["failure_type"] = labels.sensor.map(lambda s: next((v for k, v in types.items() if s in k), ""))
    labels.loc[~labels.failed, "failure_type"] = ""
    if (labels.failed & (labels.failure_type == "")).any():
        raise ValueError("a failed sensor has no over/under folder: "
                         + ", ".join(labels.sensor[labels.failed & (labels.failure_type == "")]))

    s = labels.sensor
    table = pd.DataFrame({
        "sensor": s, "ZnCl2_M": labels.ZnCl2_M, "current_uA": labels.current_uA, "time_s": labels.time_s,
        "grade": labels.tier_name, "failure_type": labels.failure_type,
        "median_SNR": labels.snr, "mean_SNR": labels.snr_mean, "snr_class": labels.class_name,
        "median_RR90_pct": s.map(usable.relative_response_90_pct.median()),
        "median_RR_peak_pct": s.map(usable.relative_response_peak_pct.median()),
        "mean_RR90_pct_0.1ppm": s.map(summary["mean_RR90_pct_0.1ppm"]),
        "mean_RR90_pct_0.5ppm": s.map(summary["mean_RR90_pct_0.5ppm"]),
        "mean_RR90_pct_1.0ppm": s.map(summary["mean_RR90_pct_1.0ppm"]),
        "ppm_vs_RR90_spearman": s.map(summary.ppm_vs_RR90_spearman),
        "median_t_peak_s": s.map(usable.t_peak_after_gas_on_s.median()),
        "direction": s.map(summary.direction), "gas_locked": labels.gas_locked,
        "median_baseline_R_ohm": s.map(summary.median_baseline_R_ohm),
        "median_noise_std_ohm": s.map(summary.median_noise_std_ohm),
        "median_relative_noise_pct": s.map(usable.relative_noise_pct.median()),
        "responses_used": labels.responses_used, "responses_detected": s.map(summary.responses_detected),
        "sem_images": s.map(sem.n_images).fillna(0).astype(int),
    })
    table.loc[(table.grade == "good") & (table.median_RR90_pct < ULTRA_GOOD_RR90_PCT), "grade"] = "ultra_good"
    order = {"ultra_good": 0, "good": 1, "working": 2, "failed": 3}
    return table.sort_values(["grade", "median_SNR"], key=lambda c: c.map(order) if c.name == "grade" else -c)


def main():
    table = build()
    wb = load_workbook(METRICS)
    if SHEET in wb.sheetnames:
        del wb[SHEET]
    ws = wb.create_sheet(SHEET, index=1)
    ws.append(list(table.columns))
    for row in table.itertuples(index=False):
        ws.append([v.item() if isinstance(v, np.generic) else v for v in row])
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions
    for i, col in enumerate(table.columns, 1):
        ws.column_dimensions[get_column_letter(i)].width = max(10, len(col) + 2)
    ws.column_dimensions["A"].width = 24
    for i, col in enumerate(table.columns, 1):
        fmt = "0.00" if table[col].dtype.kind == "f" else None
        if col.endswith("_ohm"):
            fmt = "0.00E+00"
        if fmt:
            for cell in ws.iter_cols(min_col=i, max_col=i, min_row=2):
                for c in cell:
                    c.number_format = fmt

    readme = wb["README"]
    ours = {k for k, _ in README_ROWS}
    for r in range(readme.max_row, 0, -1):  # drop rows from an earlier run
        if readme.cell(r, 1).value in ours:
            readme.delete_rows(r)
    for r in README_ROWS:
        readme.append(list(r))
    wb.save(METRICS)
    print(table.grade.value_counts().to_string(), "\n", table.failure_type.value_counts().to_string())
    print(table.groupby("grade")[["median_SNR", "median_RR90_pct", "median_baseline_R_ohm"]].median().round(2))


if __name__ == "__main__":
    main()
