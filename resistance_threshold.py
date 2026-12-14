"""Resistance-only failure screen with a two-sided threshold chosen inside cross-validation.

    python resistance_threshold.py   (after failure_screen.py)

Rule: a sensor is flagged as failed if log10 R0 < lo or log10 R0 > hi. In each training fold, (lo, hi) is
chosen to maximise Youden's J (sensitivity + specificity - 1) over all cut pairs at training values, with
one-sided rules (lo = -inf or hi = +inf) included. The held-out score is the signed distance outside the
interval, max(lo - x, x - hi), so it gives an AUC as well as a yes/no decision.
Same folds as failure_screen.py (repeated stratified 5-fold). p values: own null (labels shuffled, thresholds
re-chosen) and the best-of-all null of failure_screen.py with this rule added (39 combinations).
Output: cnn_results/failure_screen/resistance_threshold.csv and resistance_threshold_folds.csv.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from explore_features import DATASET, OUT as EXPLORE, SEED
from failure_screen import CATCH, HERE, OUT, PERMUTATIONS, REPEATS, build_inputs, null_best, screening

warnings.filterwarnings("ignore")
OWN_PERMUTATIONS = 2000


def fit_interval(x, y):
    """(lo, hi) maximising Youden's J; flagged if x < lo or x > hi."""
    cuts = np.concatenate([[-np.inf], np.sort(np.unique(x)), [np.inf]])
    pos, neg = y == 1, y == 0
    best = (-1.0, -np.inf, np.inf)
    for i, lo in enumerate(cuts):
        for hi in cuts[i:]:
            # cut points sit just below lo / just above hi: flag x < lo or x > hi
            flag = (x < lo) | (x > hi)
            j = flag[pos].mean() + (~flag[neg]).mean() - 1
            if j > best[0]:
                best = (j, lo, hi)
    return best[1], best[2]


def interval_oof(x, y, seed, record=None):
    score, flagged = np.zeros(len(y)), np.zeros(len(y))
    for repeat in range(REPEATS):
        for k, (train, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed + repeat).split(x, y)):
            lo, hi = fit_interval(x[train], y[train])
            # finite stand-ins for open sides so the score stays ordered
            lo_f = lo if np.isfinite(lo) else x.min() - 10
            hi_f = hi if np.isfinite(hi) else x.max() + 10
            score[test] += np.maximum(lo_f - x[test], x[test] - hi_f) / REPEATS
            flagged[test] += ((x[test] < lo) | (x[test] > hi)) / REPEATS
            if record is not None:
                record.append({"repeat": repeat, "fold": k, "lo_log10R": lo, "hi_log10R": hi})
    return score, flagged


def own_null(x, y, seed):
    shuffled = np.random.default_rng(seed).permutation(y)
    return roc_auc_score(shuffled, interval_oof(x, shuffled, seed)[0])


def corrected_null(inputs, x, y, seed):
    shuffled = np.random.default_rng(seed).permutation(y)  # same shuffle as null_best(seed)
    return max(null_best(inputs, y, seed), roc_auc_score(shuffled, interval_oof(x, shuffled, seed)[0]))


def main():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["baseline_R_ohm"] = sensors.sensor.map(summary.median_baseline_R_ohm)
    failed, good = sensors.failed.to_numpy(), sensors.good.to_numpy()
    y = failed.astype(int)
    x = np.log10(sensors.baseline_R_ohm.to_numpy())

    folds = []
    score, flagged = interval_oof(x, y, SEED, folds)
    auc = roc_auc_score(y, score)
    rule = flagged >= 0.5  # majority of repeats flag the sensor
    lo_all, hi_all = fit_interval(x, y)
    print(f"two-sided threshold, out-of-fold AUC {auc:.3f}")
    print(f"thresholds on all 71 (for reporting only): R0 < {10**lo_all:.3g} or R0 > {10**hi_all:.3g} ohm")
    f = pd.DataFrame(folds)
    print("fold thresholds (log10 R0):", f[["lo_log10R", "hi_log10R"]].describe().round(2).to_string(), sep="\n")
    print(f"upper side used in {np.isfinite(f.hi_log10R).mean():.0%} of folds")
    print(f"fold rule (majority over repeats): failed flagged {rule[failed].sum()}/{failed.sum()}, "
          f"working flagged {rule[~failed].sum()}/{(~failed).sum()}, good flagged {rule[good].sum()}/{good.sum()}")
    at80 = screening(score, failed, good)
    print("at 80% catch:", at80, flush=True)

    own = np.array(Parallel(n_jobs=12)(delayed(own_null)(x, y, SEED + 5000 + k) for k in range(OWN_PERMUTATIONS)))
    p_own = (1 + (own >= auc).sum()) / (OWN_PERMUTATIONS + 1)
    print(f"own null: mean {own.mean():.3f}, 95th {np.percentile(own, 95):.3f}, p = {p_own:.4f}", flush=True)

    inputs = build_inputs(sensors, dict(np.load(EXPLORE / "sensor_features.npz")))
    best = np.array(Parallel(n_jobs=12)(delayed(corrected_null)(inputs, x, y, SEED + 1000 + k) for k in range(PERMUTATIONS)))
    p_best = (1 + (best >= auc).sum()) / (PERMUTATIONS + 1)
    print(f"best-of-39 null: mean {best.mean():.3f}, 95th {np.percentile(best, 95):.3f}, p = {p_best:.4f}")

    pd.DataFrame([{"inputs": "resistance two-sided threshold", "failure_auc": auc, "p_own": p_own,
                   "p_best_of_39": p_best, "rule_failed_flagged": int(rule[failed].sum()),
                   "rule_working_flagged": int(rule[~failed].sum()), "rule_good_flagged": int(rule[good].sum()),
                   "lo_R_all": 10 ** lo_all, "hi_R_all": 10 ** hi_all, **{f"catch80_{k}": v for k, v in at80.items()}}]
                 ).to_csv(OUT / "resistance_threshold.csv", index=False)
    f.to_csv(OUT / "resistance_threshold_folds.csv", index=False)
    sensors[["sensor", "tier_name", "baseline_R_ohm"]].assign(score=score, flagged_share=flagged).to_csv(
        OUT / "resistance_threshold_scores.csv", index=False)


if __name__ == "__main__":
    main()
