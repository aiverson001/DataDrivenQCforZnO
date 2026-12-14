"""Does the SEM imaging session drive the image signal?

    python session_check.py   (after build_sem_dataset.py, explore_features.py and failure_screen.py)

Session = the imaging day(s) of a sensor's 500x images (sensors imaged on two days form their own group).
1. Does session relate to the labels (log SNR among working sensors, good, failed)?
2. Can the image features tell sessions apart?
3. The SNR ranking among working sensors (LOO ridge, best of 8 feature sets) and the screened good ranking
   (screened_ranking.py), each tested against two nulls: labels shuffled freely, and labels shuffled only
   within sessions. The within-session null keeps every session-label association, so a signal that only
   reflects session differences is not significant against it.
4. The same SNR ranking with leave-one-session-out CV, and with features centred within session.
Output: cnn_results/session_check/.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kruskal, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import screened_ranking
from early_screen import summarise
from explore_features import DATASET, OUT as EXPLORE, SEED
from explore_magnification import loso_hat, spearman_rows
from failure_screen import CATCH, HERE, OUT as SCREEN_OUT
from two_stage import fit_ridge

warnings.filterwarnings("ignore")

OUT = EXPLORE.parent / "session_check"
PERMUTATIONS = 2000
PIPELINE_PERMUTATIONS = 300


def sessions_of(sensors):
    images = pd.read_csv(DATASET / "manifest.csv").drop_duplicates(["sensor", "image_index"])
    joined = images.groupby("sensor").session.agg(lambda s: "+".join(sorted(set(s))))
    spot = images.groupby("sensor").spot_size.first()
    return sensors.sensor.map(joined).to_numpy(), sensors.sensor.map(spot).to_numpy()


def within(groups, values, rng):
    """values shuffled within each group."""
    out = values.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = values[rng.permutation(idx)]
    return out


def p_upper(null, observed):
    return (1 + (np.asarray(null) >= observed).sum()) / (len(null) + 1)


def label_vs_session(sensors, session):
    rows = []
    work = ~sensors.failed.to_numpy()
    y = sensors.log10_snr.to_numpy()[work]
    groups = [y[session[work] == g] for g in np.unique(session[work]) if (session[work] == g).sum() >= 2]
    rows.append({"test": "working log SNR differs by session (Kruskal-Wallis)", "p": kruskal(*groups).pvalue,
                 "sessions_used": len(groups)})
    rng = np.random.default_rng(SEED)
    for label in ("failed", "good"):
        target = sensors[label].to_numpy() if label == "failed" else sensors.good.to_numpy()[work]
        g = session if label == "failed" else session[work]
        stat = lambda t: pd.crosstab(g, t).pipe(lambda t2: ((t2 - t2.sum(1).to_numpy()[:, None] * t2.sum(0).to_numpy()[None] / t2.to_numpy().sum()) ** 2
                                                          / (t2.sum(1).to_numpy()[:, None] * t2.sum(0).to_numpy()[None] / t2.to_numpy().sum())).to_numpy().sum())
        observed = stat(target)
        null = [stat(rng.permutation(target)) for _ in range(PERMUTATIONS)]
        rows.append({"test": f"{label} rate differs by session (permutation chi2)", "p": p_upper(null, observed)})
    return rows


def session_from_images(features, session):
    """Balanced accuracy of predicting session from each feature set, sessions with >= 3 sensors."""
    counts = pd.Series(session).value_counts()
    keep = np.isin(session, counts[counts >= 3].index)
    y = session[keep]
    chance = 1 / len(np.unique(y))
    rows = []
    for name, X in features.items():
        model = make_pipeline(StandardScaler(), PCA(10, random_state=SEED),
                              LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))
        pred = cross_val_predict(model, X[keep], y, cv=StratifiedKFold(3, shuffle=True, random_state=SEED))
        acc = np.mean([np.mean(pred[y == g] == g) for g in np.unique(y)])
        rows.append({"test": f"session from {name}", "balanced_accuracy": acc, "chance": chance,
                     "sessions": len(np.unique(y)), "sensors": int(keep.sum())})
    return rows


def snr_ranking_tests(features, sensors, session):
    """LOO ridge Spearman among working sensors, best of 8 sets, against free and within-session nulls."""
    work = ~sensors.failed.to_numpy()
    y = sensors.log10_snr.to_numpy()[work]
    g = session[work]
    H = {name: loso_hat(X[work]) for name, X in features.items()}
    observed = {name: spearmanr(y, h @ y).statistic for name, h in H.items()}
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for null_name, shuffle in (("free", lambda: rng.permutation(y)), ("within session", lambda: within(g, y, rng))):
        perms = np.stack([shuffle() for _ in range(PERMUTATIONS)])
        per_set = {name: spearman_rows(perms, perms @ h.T) for name, h in H.items()}
        family = np.max(list(per_set.values()), axis=0)
        for name in features:
            rows.append({"test": f"working SNR ranking, {name}", "null": null_name, "spearman": observed[name],
                         "null_mean": per_set[name].mean(), "p": p_upper(per_set[name], observed[name]),
                         "p_best_of_8": p_upper(family, observed[name])})
    return rows


def leave_session_out(features, sensors, session):
    """Train on sensors from other sessions only; Spearman over all working sensors."""
    work = np.flatnonzero(~sensors.failed.to_numpy())
    y = sensors.log10_snr.to_numpy()
    days = np.array([set(s.split("+")) for s in session], dtype=object)
    rows = []
    for name, X in features.items():
        pred = np.zeros(len(y))
        for i in work:
            train = np.array([j for j in work if j != i and not (days[j] & days[i])])
            pred[i] = fit_ridge(X[train], y[train])(X[i:i + 1])[0]
        rows.append({"test": f"working SNR, leave-session-out, {name}",
                     "spearman": spearmanr(y[work], pred[work]).statistic})
    return rows


def centred_tests(features, sensors, session):
    """Features with each session's mean removed (sessions with one sensor are dropped)."""
    counts = pd.Series(session).value_counts()
    keep = np.isin(session, counts[counts >= 2].index) & ~sensors.failed.to_numpy()
    y = sensors.log10_snr.to_numpy()[keep]
    g = session[keep]
    rows, nulls = [], []
    rng = np.random.default_rng(SEED + 2)
    perms = np.stack([within(g, y, rng) for _ in range(PERMUTATIONS)])
    for name, X in features.items():
        Xc = X[keep] - pd.DataFrame(X[keep]).groupby(g).transform("mean").to_numpy()
        h = loso_hat(Xc)
        rho = spearmanr(y, h @ y).statistic
        nulls.append(spearman_rows(perms, perms @ h.T))
        rows.append({"test": f"working SNR, session-centred features, {name}", "null": "within session",
                     "spearman": rho, "sensors": int(keep.sum()), "p": p_upper(nulls[-1], rho)})
    family = np.max(nulls, axis=0)
    for row in rows:
        row["p_best_of_8"] = p_upper(family, row["spearman"])
    return rows


def screened_within_null(sensors, session, k):
    """screened_ranking null with labels shuffled within sessions of the screened set."""
    s, sets, keep = screened_set(sensors)
    g = session[keep]
    rng = np.random.default_rng(SEED + 9000 + k)
    order = within(g, np.arange(len(s)), rng)
    failed, good, tier = s.failed.to_numpy(), s.good.to_numpy(), s.tier.to_numpy()
    log_snr = s.log10_snr.to_numpy()
    sc = screened_ranking.scores(sets, log_snr[order], failed[order], tier[order], SEED + 9000 + k)
    return {name: summarise(v, good[order], failed[order]) for name, v in sc.items()}


def screened_set(sensors):
    risk = pd.read_csv(SCREEN_OUT / "failure_screen_risk.csv").set_index("sensor").risk
    r = sensors.sensor.map(risk)
    failed = sensors.failed.to_numpy()
    cut = np.sort(r[failed])[::-1][int(np.ceil(CATCH * failed.sum())) - 1]
    keep = (r < cut).to_numpy()
    s = sensors[keep].reset_index(drop=True)
    sem = {k: v[keep] for k, v in np.load(EXPLORE / "sensor_features.npz").items()}
    sets = {"SEM images": sem,
            "process settings": {"process": np.log10(s[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())},
            "baseline resistance": {"resistance": s[["log_R"]].to_numpy()}}
    return s, sets, keep


def main():
    pd.set_option("display.width", 220)
    OUT.mkdir(parents=True, exist_ok=True)
    sensors = pd.read_csv(DATASET / "sensors.csv")
    summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["log_R"] = np.log10(sensors.sensor.map(summary.median_baseline_R_ohm))
    session, spot = sessions_of(sensors)
    features = dict(np.load(EXPLORE / "sensor_features.npz"))
    print(pd.crosstab(session, sensors.tier_name).assign(spot_size=pd.Series(spot).groupby(session).first()), flush=True)

    rows = label_vs_session(sensors, session)
    rows += session_from_images(features, session)
    print(pd.DataFrame(rows).round(3).to_string(index=False), flush=True)
    rows += (ranking := snr_ranking_tests(features, sensors, session))
    print(pd.DataFrame(ranking).round(3).to_string(index=False), flush=True)
    rows += (lso := leave_session_out(features, sensors, session))
    print(pd.DataFrame(lso).round(3).to_string(index=False), flush=True)
    rows += (centred := centred_tests(features, sensors, session))
    print(pd.DataFrame(centred).round(3).to_string(index=False), flush=True)

    # The screened-set workflow (screened_ranking.py) against a within-session null.
    s, sets, keep = screened_set(sensors)
    observed = screened_ranking.scores(sets, s.log10_snr.to_numpy(), s.failed.to_numpy(), s.tier.to_numpy(), SEED)
    observed = pd.DataFrame({n: summarise(v, s.good.to_numpy(), s.failed.to_numpy()) for n, v in observed.items()}).T
    nulls = Parallel(n_jobs=12)(delayed(screened_within_null)(sensors, session, k) for k in range(PIPELINE_PERMUTATIONS))
    screened_rows = []
    for name in observed.index:
        null = pd.DataFrame([n[name] for n in nulls])
        for metric in ("good_auc_all", "good_auc_working", "top50_good_kept"):
            screened_rows.append({"test": f"screened set: {name}, {metric}", "null": "within session",
                                  "observed": observed.loc[name, metric], "null_mean": null[metric].mean(),
                                  "p": p_upper(null[metric], observed.loc[name, metric])})
    print(pd.DataFrame(screened_rows).round(3).to_string(index=False), flush=True)
    rows += screened_rows
    pd.DataFrame(rows).to_csv(OUT / "session_check.csv", index=False)


if __name__ == "__main__":
    main()
