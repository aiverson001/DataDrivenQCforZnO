"""Do ZnCl2 concentration, deposition current and deposition time explain sensor SNR?

    python explore_process.py

Uses all sensors in sensor_metrics.xlsx; no images. The design is an unreplicated 4x6x3 factorial, so
the three-way interaction doubles as the error term. Terms are tested by Freedman-Lane permutation;
models are compared by leave-one-sensor-out prediction with a permutation null.
Output: cnn_results/explore/process_*.csv.
"""
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2_contingency, kruskal, spearmanr
from sklearn.ensemble import RandomForestRegressor

warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
METRICS = HERE / "sensor_metrics.xlsx"
OUT = HERE / "cnn_results" / "explore"
FACTORS = ("ZnCl2_M", "current_uA", "time_s")
PERMUTATIONS = 10000
FOREST_PERMUTATIONS = 200
SEED = 42


def load_sensors():
    summary = pd.read_excel(METRICS, sheet_name="File summary")
    responses = pd.read_excel(METRICS, sheet_name="Responses")
    usable = responses[responses.excluded_reason.isna()]
    electrical = usable.assign(dR=usable.peak_delta_R_ohm.abs(), rel=usable.relative_response_peak_pct.abs()) \
        .groupby("file")[["baseline_R_ohm", "noise_std_ohm", "dR", "rel"]].median()
    frame = summary[["file", *FACTORS, "median_SNR", "gas_locked"]].rename(columns={"file": "sensor", "median_SNR": "snr"})
    frame = frame.join(np.log10(electrical.clip(lower=1e-9)), on="sensor")
    frame["log_snr"] = np.log10(frame.snr)
    frame["high_snr"] = np.floor(frame.snr + 0.5) > 20
    cycles = usable.groupby(["file", "cycle"]).SNR.median().unstack()
    frame["cycle_sd"] = np.log10(cycles.clip(lower=0.1)).std(axis=1, ddof=1).reindex(frame.sensor).to_numpy()
    return frame


def deviation(column):
    """Sum-to-zero coding: in a balanced design every term is orthogonal to every other."""
    levels = sorted(column.unique())
    return np.stack([(column == level).astype(float) - (column == levels[-1]).astype(float)
                     for level in levels[:-1]], axis=1)


def projection(X):
    return X @ np.linalg.pinv(X)


def fit_stat(Y, P_full, P_reduced, df_term, df_res):
    """F for each row of Y."""
    term = ((Y @ (P_full - P_reduced)) * Y).sum(1)
    residual = (Y * Y).sum(1) - ((Y @ P_full) * Y).sum(1)
    return (term / df_term) / (residual / df_res)


def anova(frame, target, rng):
    """Main effects and two-way interactions; permuted residuals of the model without the term."""
    y = frame[target].to_numpy()
    y = y - y.mean()
    n = len(y)
    terms = {name: deviation(frame[name]) for name in FACTORS}
    for a, b in combinations(FACTORS, 2):
        terms[f"{a} x {b}"] = np.stack([p * q for p in terms[a].T for q in terms[b].T], axis=1)
    intercept = np.ones((n, 1))
    full = np.hstack([intercept, *terms.values()])
    P_full = projection(full)
    df_res = n - np.linalg.matrix_rank(full)
    total = y @ y
    rows = []
    for name, columns in terms.items():
        reduced = np.hstack([intercept, *(c for other, c in terms.items() if other != name)])
        P_reduced = projection(reduced)
        df_term = np.linalg.matrix_rank(full) - np.linalg.matrix_rank(reduced)
        fitted, residual = P_reduced @ y, y - P_reduced @ y
        F = fit_stat(y[None], P_full, P_reduced, df_term, df_res)[0]
        order = rng.permuted(np.tile(np.arange(n), (PERMUTATIONS, 1)), axis=1)
        null = fit_stat(fitted + residual[order], P_full, P_reduced, df_term, df_res)
        share = y @ (P_full - P_reduced) @ y / total
        rows.append({"target": target, "term": name, "df": df_term, "share_of_variance": share,
                     "F": F, "p": (1 + (null >= F).sum()) / (PERMUTATIONS + 1)})
    rows.append({"target": target, "term": "3-way + sensor-to-sensor (residual)", "df": df_res,
                 "share_of_variance": 1 - y @ P_full @ y / total})
    return pd.DataFrame(rows)


def loo_hat(X, ridge=0.0):
    """Matrix H with leave-one-out predictions = H y, for least squares (ridge 0) or ridge on X."""
    n = len(X)
    H = np.zeros((n, n))
    for held in range(n):
        keep = np.arange(n) != held
        Xk = X[keep]
        centre = Xk.mean(0)
        Z = Xk - centre
        weights = (X[held] - centre) @ np.linalg.pinv(Z.T @ Z + ridge * np.eye(Z.shape[1])) @ Z.T
        H[held, keep] = weights + 1 / (n - 1) - weights.mean()
    return H


def rbf_hat(X, length, noise):
    """Leave-one-out hat matrix of a Gaussian process with fixed length scale and noise."""
    distance = ((X[:, None] - X[None]) ** 2).sum(-1)
    K = np.exp(-distance / (2 * length ** 2))
    n = len(X)
    H = np.zeros((n, n))
    for held in range(n):
        keep = np.arange(n) != held
        weights = K[held, keep] @ np.linalg.inv(K[np.ix_(keep, keep)] + noise * np.eye(n - 1))
        H[held, keep] = weights + (1 - weights.sum()) / (n - 1)
    return H


def r2_rows(Y, predictions):
    """Predictive R2 of each row, each sensor's baseline being the mean of the other sensors."""
    n = Y.shape[1]
    baseline = (Y.sum(1, keepdims=True) - Y) / (n - 1)
    return 1 - ((Y - predictions) ** 2).sum(1) / ((Y - baseline) ** 2).sum(1)


def design_matrices(frame):
    z = lambda column: ((np.log10(frame[column]) - np.log10(frame[column]).mean()) / np.log10(frame[column]).std()).to_numpy()
    c, i, t = z("ZnCl2_M"), z("current_uA"), z("time_s")
    charge = np.log10(frame.current_uA * frame.time_s).to_numpy()
    cat = lambda *names: np.hstack([deviation(frame[name]) for name in names])
    product = lambda a, b: np.stack([p * q for p in deviation(frame[a]).T for q in deviation(frame[b]).T], axis=1)
    return {
        "log-linear: C, I, t": np.stack([c, i, t], 1),
        "charge only (I x t)": charge[:, None],
        "log-linear + I x t": np.stack([c, i, t, i * t], 1),
        "log-linear, all pairs and squares": np.stack([c, i, t, c * i, c * t, i * t, c * c, i * i], 1),
        "categorical mains": cat(*FACTORS),
        "categorical mains + I x t": np.hstack([cat(*FACTORS), product("current_uA", "time_s")]),
        "categorical all two-way": np.hstack([cat(*FACTORS), product("ZnCl2_M", "current_uA"),
                                              product("ZnCl2_M", "time_s"), product("current_uA", "time_s")]),
    }


def forest_loo(X, y):
    out = np.zeros(len(y))
    for held in range(len(y)):
        keep = np.arange(len(y)) != held
        model = RandomForestRegressor(100, min_samples_leaf=2, random_state=SEED)
        out[held] = model.fit(X[keep], y[keep]).predict(X[held:held + 1])[0]
    return out


def compare_models(frame, target, rng, label):
    y = frame[target].to_numpy()
    n = len(y)
    order = rng.permuted(np.tile(np.arange(n), (PERMUTATIONS, 1)), axis=1)
    permuted = y[order]
    hats = {name: loo_hat(X) for name, X in design_matrices(frame).items()}
    log_x = np.stack([np.log10(frame[c]) for c in FACTORS], 1)
    log_x = (log_x - log_x.mean(0)) / log_x.std(0)
    for length in (0.5, 1.0, 2.0):
        hats[f"Gaussian process, length {length}"] = rbf_hat(log_x, length, 0.5)
    rows = []
    for name, H in hats.items():
        pred = H @ y
        r2 = r2_rows(y[None], pred[None])[0]
        null = r2_rows(permuted, permuted @ H.T)
        rows.append({"data": label, "model": name, "loo_r2": r2, "spearman": spearmanr(y, pred).statistic,
                     "mae_log10": np.abs(pred - y).mean(), "p": (1 + (null >= r2).sum()) / (PERMUTATIONS + 1),
                     "null_95pct": np.percentile(null, 95)})
    pred = forest_loo(log_x, y)
    r2 = r2_rows(y[None], pred[None])[0]
    shuffles = Parallel(n_jobs=12)(delayed(forest_loo)(log_x, y[p]) for p in order[:FOREST_PERMUTATIONS])
    null = np.array([r2_rows(y[p][None], s[None])[0] for p, s in zip(order, shuffles)])
    rows.append({"data": label, "model": "random forest", "loo_r2": r2, "spearman": spearmanr(y, pred).statistic,
                 "mae_log10": np.abs(pred - y).mean(), "p": (1 + (null >= r2).sum()) / (FOREST_PERMUTATIONS + 1),
                 "null_95pct": np.percentile(null, 95)})
    return pd.DataFrame(rows)


def time_by_current(frame, rng):
    """Slope of log SNR on log time at each current, with ZnCl2 removed; permuted within ZnCl2."""
    rows = []
    for current, group in frame.groupby("current_uA"):
        y = group.log_snr - group.groupby("ZnCl2_M").log_snr.transform("mean")
        x = np.log10(group.time_s) - np.log10(group.time_s).groupby(group.ZnCl2_M).transform("mean")
        slope = (x * y).sum() / (x * x).sum()
        null = []
        for _ in range(PERMUTATIONS // 2):
            shuffled = np.concatenate([rng.permutation(g.to_numpy()) for _, g in x.groupby(group.ZnCl2_M)])
            ordered = pd.concat([g for _, g in y.groupby(group.ZnCl2_M)]).to_numpy()
            null.append((shuffled * ordered).sum() / (x * x).sum())
        p = (1 + (np.abs(null) >= abs(slope)).sum()) / (len(null) + 1)
        rows.append({"current_uA": current, "sensors": len(group), "spearman_time": spearmanr(group.time_s, group.log_snr).statistic,
                     "decades_per_decade_time": slope, "p": p})
    table = pd.DataFrame(rows)
    ranked = table.p.sort_values()
    holm = (ranked * np.arange(len(ranked), 0, -1)).cummax().clip(upper=1)
    table["p_holm"] = holm.reindex(table.index)
    return table


def level_tables(frame):
    rows = []
    for factor in FACTORS:
        groups = [g.log_snr.to_numpy() for _, g in frame.groupby(factor)]
        print(f"{factor}: Kruskal-Wallis p {kruskal(*groups).pvalue:.3f}, "
              f"Spearman {spearmanr(frame[factor], frame.log_snr).statistic:.3f}, "
              f"gas-locked chi2 p {chi2_contingency(pd.crosstab(frame[factor], frame.gas_locked))[1]:.3f}")
        for level, group in frame.groupby(factor):
            rows.append({"factor": factor, "level": level, "sensors": len(group),
                         "geometric_mean_snr": 10 ** group.log_snr.mean(), "median_snr": group.snr.median(),
                         "gas_locked": int(group.gas_locked.sum()), "snr_gt_20": int(group.high_snr.sum())})
    return pd.DataFrame(rows)


def main():
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_rows", 200)
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    frame = load_sensors()
    print(f"{len(frame)} sensors; full factorial: {frame.groupby(list(FACTORS)).size().max() == 1 and len(frame) == 72}; "
          f"missing SNR {frame.snr.isna().sum()}; gas-locked {int(frame.gas_locked.sum())}", flush=True)

    levels = level_tables(frame)
    levels.to_csv(OUT / "process_levels.csv", index=False)
    print(levels.round(2).to_string(), flush=True)

    tables = [anova(frame, target, rng) for target in ("log_snr", "baseline_R_ohm", "noise_std_ohm", "dR", "rel")]
    effects = pd.concat(tables)
    effects.to_csv(OUT / "process_anova.csv", index=False)
    print(effects.round(3).to_string(), flush=True)

    residual_share = tables[0].share_of_variance.iloc[-1]
    df_res = tables[0].df.iloc[-1]
    residual_sd = np.sqrt(residual_share * ((frame.log_snr - frame.log_snr.mean()) ** 2).sum() / df_res)
    measurement_sd = np.sqrt(np.nanmean(frame.cycle_sd ** 2) / 3)
    print(f"residual sd {residual_sd:.3f} decades; 3-cycle measurement error {measurement_sd:.3f} decades; "
          f"total sd {frame.log_snr.std():.3f}", flush=True)

    models = pd.concat([compare_models(frame, "log_snr", rng, "all sensors"),
                        compare_models(frame[frame.gas_locked].reset_index(drop=True), "log_snr", rng, "gas-locked only")])
    models.to_csv(OUT / "process_models.csv", index=False)
    print(models.round(3).to_string(), flush=True)

    slopes = time_by_current(frame, rng)
    slopes.to_csv(OUT / "process_time_by_current.csv", index=False)
    print(slopes.round(3).to_string())


if __name__ == "__main__":
    main()
