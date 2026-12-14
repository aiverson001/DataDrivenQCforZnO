"""Early screening for good sensors from 500x SEM images, without sensing experiments.

    python early_screen.py   (after build_sem_dataset.py and explore_features.py)

Stage 2 of two_stage.py as a screen: ridge on 3 whitened PCA components predicts log10 SNR, trained on the
working sensors of the training folds (feature set picked by inner leave-one-out), then applied to every
held-out sensor, failed ones included, since failure is unknown before testing.
Scored on all 71 sensors: AUC for good vs rest, and what a "test only the top X%" rule keeps.
Null: sensor labels (SNR, tier) shuffled together, whole pipeline rerun.
Compared with the same ridge on process settings, and with both scores averaged.
Output: cnn_results/early_screen/.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from explore_features import DATASET, OUT as EXPLORE, SEED
from two_stage import fit_ridge, pick_stage2

warnings.filterwarnings("ignore")

OUT = EXPLORE.parent / "early_screen"
REPEATS = 10
PERMUTATIONS = 300
TOP_SHARES = (0.25, 0.5)


def screen_scores(features, log_snr, failed, tier, seed):
    """Out-of-fold predicted log SNR for every sensor, averaged over repeats."""
    out = np.zeros(len(tier))
    for repeat in range(REPEATS):
        for train, test in StratifiedKFold(5, shuffle=True, random_state=seed + repeat).split(tier, tier):
            work = train[~failed[train]]
            name = pick_stage2({k: v[work] for k, v in features.items()}, log_snr[work])
            out[test] += fit_ridge(features[name][work], log_snr[work])(features[name][test]) / REPEATS
    return out


def summarise(score, good, failed):
    row = {"good_auc_all": roc_auc_score(good, score),
           "good_auc_working": roc_auc_score(good[~failed], score[~failed]),
           "failed_auc": roc_auc_score(failed, -score)}  # >0.5: failed sensors ranked low
    order = np.argsort(-score)
    for share in TOP_SHARES:
        top = order[:int(round(share * len(score)))]
        row[f"top{int(share * 100)}_good_rate"] = good[top].mean()
        row[f"top{int(share * 100)}_good_kept"] = good[top].sum() / good.sum()
        row[f"top{int(share * 100)}_failed_rate"] = failed[top].mean()
    return row


def all_scores(sets, log_snr, failed, tier, seed):
    s = {name: screen_scores(f, log_snr, failed, tier, seed) for name, f in sets.items()}
    s["images + process (mean rank)"] = rankdata(s["SEM images"]) + rankdata(s["process settings"])
    return s


def null_run(sets, log_snr, failed, good, tier, k):
    order = np.random.default_rng(SEED + 5000 + k).permutation(len(tier))
    s = all_scores(sets, log_snr[order], failed[order], tier[order], SEED + 5000 + k)
    return {name: summarise(v, good[order], failed[order]) for name, v in s.items()}


def main():
    pd.set_option("display.width", 220)
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    failed, good, tier = sensors.failed.to_numpy(), sensors.good.to_numpy(), sensors.tier.to_numpy()
    log_snr = sensors.log10_snr.to_numpy()
    sets = {"SEM images": dict(np.load(EXPLORE / "sensor_features.npz")),
            "process settings": {"process": np.log10(sensors[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())}}
    print(f"{len(sensors)} sensors: good {good.sum()} ({good.mean():.0%}), failed {failed.sum()}", flush=True)

    scores = all_scores(sets, log_snr, failed, tier, SEED)
    observed = pd.DataFrame({name: summarise(v, good, failed) for name, v in scores.items()}).T
    nulls = Parallel(n_jobs=12)(delayed(null_run)(sets, log_snr, failed, good, tier, k) for k in range(PERMUTATIONS))
    rows = []
    for name in observed.index:
        null = pd.DataFrame([n[name] for n in nulls])
        for metric, value in observed.loc[name].items():
            rows.append({"predictor": name, "metric": metric, "observed": value, "null_mean": null[metric].mean(),
                         "null_95pct": null[metric].quantile(0.95),
                         "p": (1 + (null[metric] >= value).sum()) / (PERMUTATIONS + 1)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "early_screen_metrics.csv", index=False)
    print(table.round(3).to_string(index=False))

    # Images beyond process: does the image score still rank good sensors within process-matched strata?
    resid = rankdata(scores["SEM images"]) - np.polyval(np.polyfit(rankdata(scores["process settings"]),
                                                                     rankdata(scores["SEM images"]), 1),
                                                          rankdata(scores["process settings"]))
    print(f"\ncorr(image score, process score) = {np.corrcoef(scores['SEM images'], scores['process settings'])[0, 1]:.3f}")
    print(f"image score with the process-score part removed: good AUC {roc_auc_score(good, resid):.3f}")

    view = sensors[["sensor", "tier_name", "snr"]].assign(
        image_pred_snr=10 ** scores["SEM images"], process_pred_snr=10 ** scores["process settings"],
        image_rank=rankdata(-scores["SEM images"]).astype(int))
    view.sort_values("image_rank").to_csv(OUT / "early_screen_ranking.csv", index=False)
    top = view.sort_values("image_rank").head(int(round(0.25 * len(view))))
    print("\nimage top 25%:\n" + top.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
