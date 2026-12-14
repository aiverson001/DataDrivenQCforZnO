"""Device-level bootstrap CIs for the Chapter 2 failure screen and screened ranking.
Run with cwd = sensor_sig_metric. Reuses the authors' pipelines; resamples devices on fixed OOF scores."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path.cwd(); sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
from failure_screen import build_inputs, oof_risk, CATCH, OUT
from explore_features import DATASET, OUT as EXPLORE, SEED
from early_screen import screen_scores

B = 4000
rng = np.random.default_rng(0)


def boot(y, scores, pairs):
    """scores: dict name->array. Returns CI table for each AUC and each (a,b) difference a-b."""
    n = len(y); res = {k: [] for k in scores}; dres = {p: [] for p in pairs}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        a = {k: roc_auc_score(y[i], v[i]) for k, v in scores.items()}
        for k in a: res[k].append(a[k])
        for p in pairs: dres[p].append(a[p[0]] - a[p[1]])
    rows = []
    for k, v in scores.items():
        v_ = np.array(res[k]); rows.append([k, roc_auc_score(y, v), *np.percentile(v_, [2.5, 97.5]), v_.std()])
    for p in pairs:
        d = np.array(dres[p]); obs = roc_auc_score(y, scores[p[0]]) - roc_auc_score(y, scores[p[1]])
        rows.append([f"{p[0]}  MINUS  {p[1]}", obs, *np.percentile(d, [2.5, 97.5]), d.std()])
    return pd.DataFrame(rows, columns=["quantity", "observed", "lo95", "hi95", "boot_se"])


sensors = pd.read_csv(DATASET / "sensors.csv")
summary = pd.read_excel(HERE / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
sensors["baseline_R_ohm"] = sensors.sensor.map(summary.median_baseline_R_ohm)
failed, good = sensors.failed.to_numpy(), sensors.good.to_numpy()
y = failed.astype(int)
sem = dict(np.load(EXPLORE / "sensor_features.npz"))
inputs = build_inputs(sensors, sem)

# ---- step 1: failure screen (random forest, as in the chapter)
s1 = {"R+P": oof_risk(*inputs["resistance + process"], y, "random forest", SEED)}
for k in sem:
    s1[f"R+P+SEM {k}"] = oof_risk(*inputs[f"resistance + process + SEM {k}"], y, "random forest", SEED)
    s1[f"SEM {k}"] = oof_risk(*inputs[f"SEM {k}"], y, "random forest", SEED)
pairs1 = [(f"R+P+SEM {k}", "R+P") for k in sem]
t1 = boot(y, s1, pairs1)
print(f"STEP 1: {len(y)} devices, {y.sum()} failed\n" + t1.round(3).to_string(index=False), flush=True)

# ---- step 2: screened ranking
sensors["risk"] = s1["R+P"]
sensors["log_R"] = np.log10(sensors.baseline_R_ohm)
cut = np.sort(sensors.risk[failed])[::-1][int(np.ceil(CATCH * failed.sum())) - 1]
keep = (sensors.risk < cut).to_numpy()
s = sensors[keep].reset_index(drop=True)
f2, g2, tier = s.failed.to_numpy(), s.good.to_numpy(), s.tier.to_numpy()
log_snr = s.log10_snr.to_numpy()
sets = {"SEM": {k: v[keep] for k, v in sem.items()},
        "process": {"process": np.log10(s[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())}}
s2 = {n: screen_scores(f, log_snr, f2, tier, SEED) for n, f in sets.items()}
s2["SEM+process (mean rank)"] = rankdata(s2["SEM"]) + rankdata(s2["process"])
t2 = boot(g2.astype(int), s2, [("SEM+process (mean rank)", "process"), ("process", "SEM")])
print(f"\nSTEP 2: screened {len(s)} devices, good {g2.sum()}\n" + t2.round(3).to_string(index=False))
pd.concat([t1.assign(step=1), t2.assign(step=2)]).to_csv(Path(sys.argv[1]) / "ch2_ci.csv", index=False)
