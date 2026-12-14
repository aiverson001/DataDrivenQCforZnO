"""Rank good sensors among those that pass the failure screen (failure_screen.py), using 500x SEM features.

    python screened_ranking.py   (after failure_screen.py)

The screened set: sensors below the risk cut that catches 80% of failures, with the out-of-fold risk of the
best screen (resistance + process, random forest). The 4 failures that pass stay in, as they would in practice.
Within that set: ridge on log10 SNR trained on the working sensors of the training folds, applied to every
held-out sensor (early_screen.screen_scores). Null: labels shuffled within the screened set, pipeline rerun.
Output: cnn_results/failure_screen/screened_ranking.csv.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata

from early_screen import screen_scores, summarise
from explore_features import DATASET, OUT as EXPLORE, SEED
from failure_screen import CATCH, HERE, OUT

warnings.filterwarnings("ignore")

PERMUTATIONS = 300


def scores(sets, log_snr, failed, tier, seed):
    s = {name: screen_scores(f, log_snr, failed, tier, seed) for name, f in sets.items()}
    s["SEM + process (mean rank)"] = rankdata(s["SEM images"]) + rankdata(s["process settings"])
    return s


def null_run(sets, log_snr, failed, good, tier, k):
    order = np.random.default_rng(SEED + 7000 + k).permutation(len(tier))
    s = scores(sets, log_snr[order], failed[order], tier[order], SEED + 7000 + k)
    return {name: summarise(v, good[order], failed[order]) for name, v in s.items()}


def main():
    pd.set_option("display.width", 220)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    risk = pd.read_csv(OUT / "failure_screen_risk.csv").set_index("sensor").risk
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["risk"] = sensors.sensor.map(risk)
    sensors["log_R"] = np.log10(sensors.sensor.map(summary.median_baseline_R_ohm))
    failed_all = sensors.failed.to_numpy()
    cut = np.sort(sensors.risk[failed_all])[::-1][int(np.ceil(CATCH * failed_all.sum())) - 1]
    keep = (sensors.risk < cut).to_numpy()

    s = sensors[keep].reset_index(drop=True)
    failed, good, tier = s.failed.to_numpy(), s.good.to_numpy(), s.tier.to_numpy()
    log_snr = s.log10_snr.to_numpy()
    print(f"screened set: {len(s)} sensors, good {good.sum()} ({good.mean():.0%}), "
          f"working not good {(~good & ~failed).sum()}, failed {failed.sum()}", flush=True)

    sem = {k: v[keep] for k, v in np.load(EXPLORE / "sensor_features.npz").items()}
    sets = {"SEM images": sem,
            "process settings": {"process": np.log10(s[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())},
            "baseline resistance": {"resistance": s[["log_R"]].to_numpy()}}
    observed_scores = scores(sets, log_snr, failed, tier, SEED)
    observed = pd.DataFrame({n: summarise(v, good, failed) for n, v in observed_scores.items()}).T
    nulls = Parallel(n_jobs=12)(delayed(null_run)(sets, log_snr, failed, good, tier, k) for k in range(PERMUTATIONS))
    rows = []
    for name in observed.index:
        null = pd.DataFrame([n[name] for n in nulls])
        for metric in ("good_auc_all", "good_auc_working", "top25_good_rate", "top50_good_kept", "top50_failed_rate"):
            rows.append({"predictor": name, "metric": metric, "observed": observed.loc[name, metric],
                         "null_mean": null[metric].mean(), "null_95pct": null[metric].quantile(0.95),
                         "p": (1 + (null[metric] >= observed.loc[name, metric]).sum()) / (PERMUTATIONS + 1)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "screened_ranking.csv", index=False)
    print(table.round(3).to_string(index=False))

    view = s[["sensor", "tier_name", "snr"]].assign(image_pred_snr=10 ** observed_scores["SEM images"])
    view = view.sort_values("image_pred_snr", ascending=False).reset_index(drop=True)
    view.to_csv(OUT / "screened_image_ranking.csv", index=False)
    print("\nimage ranking of the screened set:\n" + view.round(1).to_string())


if __name__ == "__main__":
    main()
