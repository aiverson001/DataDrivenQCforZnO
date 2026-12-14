"""The 4 replicate sensors as a held-out check of the frozen screening workflow.

    python replicate_holdout.py [feature_set]   (after replicate_analysis.py, failure_screen.py, screened_ranking.py)

With a feature_set argument (e.g. rn50_patch_l2, the most session-robust set in session_check.py) the SEM set is
fixed instead of picked, and outputs go to cnn_results/replicate_holdout_<feature_set>/.

Frozen on the 71 originals, then applied once to the replicates (new devices, SEM session 2026-03-31):
1. Failure screen: resistance + process random forest, cut = out-of-fold risk that catches 80% of failures.
2. Ranking: ridge on log10 SNR from SEM (feature set picked by leave-one-out on the 37 screened working
   originals) and from process settings; each replicate's prediction is placed as a percentile among the 41
   screened originals; combined = mean of the two percentiles; "gas-test" if in the top half.
3. Device-level check: the same recipe gives the same process prediction, so only images can follow a
   replicate's SNR away from its original. Image prediction difference (replicate - original) vs measured
   difference, with the original left out of training.
4. Transfer check: do images predict log baseline R of the replicates (ridge trained on the 71 originals)?
Measured replicate values come from replicate_analysis.py (median over the 6 shared ppm levels).
Output: cnn_results/replicate_holdout/.
"""
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from explore_features import OUT as EXPLORE, DATASET, Patches, WholeImages, embed, handcrafted, sensor_means
from failure_screen import CATCH, HERE, OUT as SCREEN_OUT, make_model
from two_stage import fit_ridge, pick_stage2

warnings.filterwarnings("ignore")

FIXED_SET = sys.argv[1] if len(sys.argv) > 1 else None
OUT = EXPLORE.parent / ("replicate_holdout" + (f"_{FIXED_SET}" if FIXED_SET else ""))
REPLICATES = EXPLORE / "replicates"
GOOD_SNR = 25  # proxy: the replicates have no visual grade; originals' good list starts at SNR 24.6


def replicate_features():
    cache = REPLICATES / "replicate_features.npz"
    manifest = pd.read_csv(HERE / "sem_replicate_dataset" / "manifest.csv")
    order = sorted(manifest.sensor.unique())
    if cache.exists():
        return order, dict(np.load(cache))
    rc = manifest.patch.str.extract(r"_r(\d+)_c(\d+)\.png$").astype(int)
    manifest["patch_row"], manifest["patch_col"] = rc[0], rc[1]
    crafted = np.nan_to_num(np.stack([handcrafted(p) for p in manifest.patch]), posinf=0, neginf=0)
    features = {"handcrafted_all": sensor_means(crafted, manifest.sensor, order),
                "handcrafted_no_intensity": sensor_means(crafted[:, 7:], manifest.sensor, order)}
    l2, l3, l4 = embed(Patches(manifest), 64)
    features |= {f"rn50_patch_{n}": sensor_means(v, manifest.sensor, order) for n, v in (("l2", l2), ("l3", l3), ("l4", l4))}
    whole = WholeImages(manifest)
    l2, l3, l4 = embed(whole, 16)
    owners = [g.sensor.iloc[0] for g in whole.groups]
    features |= {f"rn50_whole_{n}": sensor_means(v, owners, order) for n, v in (("l2", l2), ("l3", l3), ("l4", l4))}
    np.savez(cache, **features)
    return order, features


def resistance_process(frame, median_log_r):
    log_r = np.log10(frame.baseline_R_ohm.to_numpy())
    return np.column_stack([log_r, (log_r - median_log_r) ** 2,
                            np.log10(frame[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())])


def percentile(value, reference):
    return (reference < value).mean() * 100


def main():
    pd.set_option("display.width", 220)
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["baseline_R_ohm"] = sensors.sensor.map(summary.median_baseline_R_ohm)
    original = dict(np.load(EXPLORE / "sensor_features.npz"))
    order, rep_feat = replicate_features()

    pairs = pd.read_csv(REPLICATES / "replicate_pairs.csv")
    rep = pairs[pairs.test == "replicate"].set_index("file").loc[order].reset_index().rename(columns={"file": "sensor"})
    first = pairs[pairs.test == "replicate 1st test"].set_index("file").snr
    orig_common = pairs[pairs.test == "original"].set_index("file").snr
    key = sensors.set_index("sensor")
    rep[["ZnCl2_M", "current_uA", "time_s"]] = key.loc[rep.sensor, ["ZnCl2_M", "current_uA", "time_s"]].to_numpy()
    own = np.array([int(np.flatnonzero(sensors.sensor == s)[0]) for s in rep.sensor])

    # 1. Failure screen, frozen.
    median_log_r = np.median(np.log10(sensors.baseline_R_ohm))
    screen = make_model(5, 0, "random forest").fit(resistance_process(sensors, median_log_r), sensors.failed.astype(int))
    oof = pd.read_csv(SCREEN_OUT / "failure_screen_risk.csv").set_index("sensor").risk.reindex(sensors.sensor).to_numpy()
    failed = sensors.failed.to_numpy()
    cut = np.sort(oof[failed])[::-1][int(np.ceil(CATCH * failed.sum())) - 1]
    rep["risk"] = screen.predict_proba(resistance_process(rep, median_log_r))[:, 1]
    rep["passes_screen"] = rep.risk < cut
    print(f"screen cut (80% of failures caught, out-of-fold): risk >= {cut:.3f}", flush=True)

    # 2. Ranking within the screened originals, frozen.
    keep = oof < cut
    screened = sensors[keep]
    work = np.flatnonzero(keep & ~failed)
    y = sensors.log10_snr.to_numpy()
    sem_name = FIXED_SET or pick_stage2({k: v[work] for k, v in original.items()}, y[work])
    sem_model = fit_ridge(original[sem_name][work], y[work])
    proc = np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())
    proc_model = fit_ridge(proc[work], y[work])
    ref_sem, ref_proc = sem_model(original[sem_name][keep]), proc_model(proc[keep])
    ref_combined = (rankdata(ref_sem) + rankdata(ref_proc)) / 2
    rep_proc = np.log10(rep[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())
    rep["sem_pred_snr"] = 10 ** sem_model(rep_feat[sem_name])
    rep["process_pred_snr"] = 10 ** proc_model(rep_proc)
    rep["sem_pct"] = [percentile(v, ref_sem) for v in np.log10(rep.sem_pred_snr)]
    rep["process_pct"] = [percentile(v, ref_proc) for v in np.log10(rep.process_pred_snr)]
    ref_pct = (np.array([percentile(v, ref_sem) for v in ref_sem]) + np.array([percentile(v, ref_proc) for v in ref_proc])) / 2
    rep["combined_pct"] = (rep.sem_pct + rep.process_pct) / 2
    rep["gas_test"] = rep.passes_screen & (rep.combined_pct >= np.median(ref_pct))
    rep["measured_snr"] = rep.snr
    rep["measured_snr_1st_test"] = rep.sensor.map(first)
    rep["original_snr"] = rep.sensor.map(orig_common)
    rep["good_proxy"] = rep.measured_snr >= GOOD_SNR
    print(f"SEM feature set picked: {sem_name}; screened originals: {keep.sum()}, working used: {len(work)}")
    cols = ["sensor", "baseline_R_ohm", "risk", "passes_screen", "sem_pred_snr", "process_pred_snr", "sem_pct",
            "process_pct", "combined_pct", "gas_test", "measured_snr", "measured_snr_1st_test", "original_snr", "good_proxy"]
    print(rep[cols].round(2).to_string(index=False), flush=True)
    order_rows = []
    for name in original:
        pred = fit_ridge(original[name][work], y[work])(rep_feat[name])
        order_rows.append({"features": name, "picked": name == sem_name,
                           "spearman_pred_vs_measured_snr": spearmanr(pred, np.log10(rep.measured_snr)).statistic})
    print("\nreplicate ordering by SEM-predicted SNR, every feature set (frozen models):")
    print(pd.DataFrame(order_rows).round(2).to_string(index=False))
    print(f"process settings: {spearmanr(rep.process_pred_snr, rep.measured_snr).statistic:.2f}")

    # 3. Device-level: replicate vs original image prediction, original left out of training.
    rows = []
    for j, (i, s) in enumerate(zip(own, rep.sensor)):
        train = np.setdiff1d(work, [i])
        for name in (sem_name, *original):
            model = fit_ridge(original[name][train], y[train])
            rows.append({"sensor": s, "features": name,
                         "pred_original": float(model(original[name][i:i + 1])[0]),
                         "pred_replicate": float(model(rep_feat[name][j:j + 1])[0])})
    device = pd.DataFrame(rows).drop_duplicates(["sensor", "features"])
    measured = np.log10(rep.set_index("sensor").measured_snr) - np.log10(rep.set_index("sensor").original_snr)
    device["pred_diff"] = device.pred_replicate - device.pred_original
    device["measured_diff"] = device.sensor.map(measured)
    summary_rows = []
    for name, g in device.groupby("features", sort=False):
        rho = spearmanr(g.pred_diff, g.measured_diff).statistic
        signs = int((np.sign(g.pred_diff) == np.sign(g.measured_diff)).sum())
        summary_rows.append({"features": name, "spearman_of_differences": rho, "signs_agree_of_4": signs,
                             "picked": name == sem_name})
    device_summary = pd.DataFrame(summary_rows)
    print("\nlog10 SNR, replicate minus original (measured vs image-predicted, original held out):")
    print(device[device.features == sem_name][["sensor", "measured_diff", "pred_diff"]].round(3).to_string(index=False))
    print(device_summary.round(3).to_string(index=False))
    print("Spearman of 4 pairs: exact one-sided p for rho = 1 is 1/24 = 0.042; nothing lower is possible.")

    # 4. Transfer: images -> log baseline R.
    log_r = np.log10(sensors.baseline_R_ohm.to_numpy())
    transfer = []
    for name in original:
        pred = fit_ridge(original[name], log_r)(rep_feat[name])
        transfer.append({"features": name, **{s: round(p, 2) for s, p in zip(rep.sensor, pred)},
                         "spearman_vs_measured": spearmanr(pred, np.log10(rep.baseline_R_ohm)).statistic})
    transfer = pd.DataFrame(transfer)
    print("\npredicted log10 baseline R of replicates; measured:",
          dict(zip(rep.sensor, np.log10(rep.baseline_R_ohm).round(2))))
    print(transfer.round(2).to_string(index=False))

    rep[cols].to_csv(OUT / "replicate_workflow.csv", index=False)
    device.to_csv(OUT / "replicate_device_differences.csv", index=False)
    transfer.to_csv(OUT / "replicate_resistance_transfer.csv", index=False)


if __name__ == "__main__":
    main()
