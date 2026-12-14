"""Figures for the CEJ manuscript, from the saved results and the analysis modules in the parent folder.

    python manuscript_cej/make_figures.py

Writes manuscript_cej/figures/*.pdf and prints every number a figure shows, so the text can be checked.
"""
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

import failure_screen  # noqa: E402
import screened_ranking  # noqa: E402
from build_sem_dataset import read_settings  # noqa: E402
from early_screen import screen_scores  # noqa: E402
from explore_features import DATASET, OUT as EXPLORE, SEED  # noqa: E402
from explore_magnification import loso_hat, spearman_rows  # noqa: E402

FIG = HERE / "figures"
RESULTS = ROOT / "cnn_results"
Image.MAX_IMAGE_PIXELS = None

# Reference categorical palette (dataviz skill), fixed order; text stays in ink colours.
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
TIER_COLOUR = {"good": BLUE, "working": AQUA, "failed": ORANGE}
SINGLE, DOUBLE = 3.54, 7.48  # inches: Elsevier 90 mm and 190 mm columns

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def panel_label(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK, va="bottom")


def load_sensors():
    sensors = pd.read_csv(DATASET / "sensors.csv")
    summary = pd.read_excel(ROOT / "sensor_metrics.xlsx", sheet_name="File summary").set_index("file")
    sensors["baseline_R_ohm"] = sensors.sensor.map(summary.median_baseline_R_ohm)
    sensors["log_R"] = np.log10(sensors.baseline_R_ohm)
    mode = {p.stem: p.parent.name for p in (ROOT / "failed_sensor_plots").glob("*/*.png")}
    sensors["mode"] = sensors.sensor.map(mode).fillna("")
    return sensors


def fig_landscape(s):
    """Tier composition across each process factor, and SNR against baseline resistance."""
    fig = plt.figure(figsize=(DOUBLE, 2.3))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 0.8, 1.35, 1.6], wspace=0.45)
    order = ["failed", "working", "good"]
    for k, (factor, label, fmt) in enumerate((("ZnCl2_M", "ZnCl$_2$ (M)", "{:g}"), ("time_s", "Deposition time (s)", "{:g}"),
                                              ("current_uA", "Current", None))):
        ax = fig.add_subplot(grid[k])
        table = pd.crosstab(s[factor], s.tier_name).reindex(columns=order, fill_value=0)
        share = table.div(table.sum(1), axis=0)
        x = np.arange(len(table))
        bottom = np.zeros(len(table))
        for tier in order:
            ax.bar(x, share[tier], 0.72, bottom=bottom, color=TIER_COLOUR[tier], edgecolor="white", linewidth=1,
                   label=tier)
            bottom += share[tier]
        names = [(fmt.format(v) if fmt else (f"{v // 1000:g} mA" if v >= 1000 else f"{v:g} µA")) for v in table.index]
        ax.set_xticks(x, [f"{nm}\n({n})" for nm, n in zip(names, table.sum(1))] if k < 2 else names,
                      rotation=0 if k < 2 else 45, fontsize=6.5)
        ax.set_xlabel(label)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Share of sensors" if k == 0 else "")
        ax.grid(axis="x", visible=False)
        panel_label(ax, "abc"[k], x=-0.3 if k == 0 else -0.22)
        print(f"[fig2] {factor}:\n{table}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TIER_COLOUR[t]) for t in reversed(order)]
    fig.legend(handles, [t.capitalize() for t in reversed(order)], loc="upper center", ncol=3,
               bbox_to_anchor=(0.36, 1.1))

    ax = fig.add_subplot(grid[3])
    for tier in order:
        d = s[s.tier_name == tier]
        ax.scatter(d.log_R, d.log10_snr, s=16, color=TIER_COLOUR[tier], edgecolor="white", linewidth=0.6, label=tier.capitalize(), zorder=3)
    ax.axvline(3, color=MUTED, lw=0.8, ls="--")
    ax.set_ylim(0.0, 2.55)
    ax.text(3.08, 0.03, "1 kΩ", color=INK2, fontsize=6.5)
    ax.set_xlabel("log$_{10}$ baseline resistance (Ω)")
    ax.set_ylabel("log$_{10}$ SNR")
    panel_label(ax, "d", x=-0.2)
    fig.savefig(FIG / "fig2_landscape.pdf")
    plt.close(fig)


def sem_image(sensor, index=1, width=900):
    manifest = pd.read_csv(DATASET / "manifest.csv").drop_duplicates(["sensor", "image_index"])
    row = manifest[(manifest.sensor == sensor) & (manifest.image_index == index)].iloc[0]
    settings = read_settings(row.source_path)
    with Image.open(row.source_path) as im:
        area = im.convert("L").crop((0, 0, settings["width_px"], settings["banner_top_px"]))
    field_um = settings["pixel_nm"] * settings["width_px"] / 1000
    height = int(round(width * area.size[1] / area.size[0]))
    return np.asarray(area.resize((width, height), Image.LANCZOS)), field_um


def fig_sem(s):
    picks = [("0.05MZnCl2-5mA-60s", "Failed: over-deposited"), ("0.05MZnCl2-250uA-10s", "Failed: under-deposited"),
             ("0.2MZnCl2-500uA-30s", "Working"), ("0.1MZnCl2-250uA-60s", "Good")]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 1.55))
    for k, (ax, (sensor, title)) in enumerate(zip(axes, picks)):
        img, field = sem_image(sensor)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_axis_off()
        bar_px = img.shape[1] * 200 / field
        x0, y0 = img.shape[1] * 0.05, img.shape[0] * 0.9
        ax.plot([x0, x0 + bar_px], [y0, y0], color="white", lw=2.2, solid_capstyle="butt")
        ax.text(x0 + bar_px / 2, y0 - img.shape[0] * 0.04, "200 µm", color="white", ha="center", va="bottom", fontsize=6)
        r = s.set_index("sensor").loc[sensor]
        name = sensor.replace("MZnCl2", " M").replace("-", ", ").replace("uA", " µA").replace("mA", " mA")
        ax.set_title(f"({'abcd'[k]}) {title}\n{name}; SNR {r.snr:.1f}", fontsize=6.8, loc="left", color=INK)
        print(f"[fig3] {sensor}: tier {r.tier_name}, mode {r['mode']}, SNR {r.snr:.2f}, R0 {r.baseline_R_ohm:.3g}")
    fig.subplots_adjust(wspace=0.04)
    fig.savefig(FIG / "fig3_sem_examples.pdf", dpi=300)
    plt.close(fig)


def fig_ranking(s, features):
    """Out-of-fold SEM prediction of log SNR among working sensors; free vs within-session null."""
    failed, tier = s.failed.to_numpy(), s.tier.to_numpy()
    y = s.log10_snr.to_numpy()
    pred = screen_scores(features, y, failed, tier, SEED)
    work = ~failed
    rho = spearmanr(y[work], pred[work]).statistic
    good_auc = roc_auc_score(s.good[work], pred[work])
    print(f"[fig4a] out-of-fold (10x5-fold, nested set choice): working Spearman {rho:.3f}, good-vs-working AUC {good_auc:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.72, 2.3), gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    for t in ("working", "good"):
        m = work & (s.tier_name == t).to_numpy()
        ax.scatter(pred[m], y[m], s=16, color=TIER_COLOUR[t], edgecolor="white", linewidth=0.6, label=t.capitalize(), zorder=3)
    ax.set_xlabel("SEM-predicted log$_{10}$ SNR (held out)")
    ax.set_ylabel("Measured log$_{10}$ SNR")
    ax.set_title(f"ρ = {rho:.2f}, n = {work.sum()}", fontsize=6.8, color=INK, loc="right")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handletextpad=0.2)
    panel_label(ax, "a", x=-0.24)

    # Null distributions of the best-of-8 leave-one-out Spearman (as in session_check.py).
    from session_check import sessions_of, within  # noqa: E402
    session, _ = sessions_of(s)
    yw, g = y[work], session[work]
    H = [loso_hat(X[work]) for X in features.values()]
    observed = max(spearmanr(yw, h @ yw).statistic for h in H)
    rng = np.random.default_rng(SEED + 1)
    nulls = {}
    for name, shuffle in (("Free shuffle", lambda: rng.permutation(yw)),
                          ("Within-session shuffle", lambda: within(g, yw, rng))):
        perms = np.stack([shuffle() for _ in range(2000)])
        nulls[name] = np.max([spearman_rows(perms, perms @ h.T) for h in H], axis=0)
    ax = axes[1]
    bins = np.linspace(-0.6, 0.6, 41)
    for (name, null), colour in zip(nulls.items(), (MUTED, YELLOW)):
        ax.hist(null, bins=bins, histtype="step", color=colour, lw=1.4, label=name)
        print(f"[fig4b] {name}: null mean {null.mean():.3f}, 95th {np.percentile(null, 95):.3f}, "
              f"p {(1 + (null >= observed).sum()) / 2001:.4f}")
    ax.axvline(observed, color=BLUE, lw=1.6)
    ax.text(observed - 0.02, ax.get_ylim()[1] * 0.97, f"observed\n{observed:.2f}", color=INK, fontsize=6.5, va="top",
            ha="right")
    ax.set_xlabel("Best-of-8 leave-one-out Spearman ρ")
    ax.set_ylabel("Permutations")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.2)
    panel_label(ax, "b", x=-0.24)
    print(f"[fig4b] observed best-of-8 LOO Spearman {observed:.3f}")
    fig.savefig(FIG / "fig4_snr_ranking.pdf")
    plt.close(fig)


def fig_screen(s, features):
    """Failure screen ROC, and good sensors captured against share of the screened set tested."""
    failed, good = s.failed.to_numpy(), s.good.to_numpy()
    y = failed.astype(int)
    inputs = failure_screen.build_inputs(s, features)
    table = pd.read_csv(RESULTS / "failure_screen" / "failure_screen.csv")
    best_sem = table[table.inputs.str.startswith("SEM ")].sort_values("failure_auc").iloc[-1]
    curves = [("resistance + process", "random forest", "Resistance + process", BLUE),
              ("resistance", "logistic", "Resistance only", AQUA),
              ("process", "random forest", "Process only", VIOLET),
              (best_sem.inputs, best_sem.model, "SEM only (best of 8)", ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE * 0.72, 2.4), gridspec_kw={"wspace": 0.38})
    ax = axes[0]
    for key, model, label, colour in curves:
        X, n = inputs[key]
        risk = failure_screen.oof_risk(X, n, y, model, SEED)
        fpr, tpr, _ = roc_curve(y, risk)
        auc = roc_auc_score(y, risk)
        ax.plot(fpr, tpr, color=colour, lw=1.6, label=f"{label} ({auc:.2f})")
        print(f"[fig5a] {label}: AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("Working sensors flagged (FPR)")
    ax.set_ylabel("Failed sensors flagged (TPR)")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=6, title="AUC in brackets",
              title_fontsize=6)
    panel_label(ax, "a", x=-0.26)

    s2, sets, keep = _screened(s)
    sc = screened_ranking.scores(sets, s2.log10_snr.to_numpy(), s2.failed.to_numpy(), s2.tier.to_numpy(), SEED)
    g2 = s2.good.to_numpy()
    ax = axes[1]
    frac = np.arange(1, len(g2) + 1) / len(g2)
    for name, label, colour in (("SEM + process (mean rank)", "SEM + process", BLUE), ("SEM images", "SEM only", ORANGE),
                                ("process settings", "Process only", VIOLET)):
        order = np.argsort(-sc[name])
        captured = np.cumsum(g2[order]) / g2.sum()
        ax.plot(frac, captured, color=colour, lw=1.6, label=label, drawstyle="steps-post")
        half = int(round(0.5 * len(g2)))
        print(f"[fig5b] {label}: AUC good vs rest {roc_auc_score(g2, sc[name]):.3f}; top {half} hold "
              f"{g2[order[:half]].sum()} of {g2.sum()} good")
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--", label="Random order")
    ax.axvline(0.5, color=GRID, lw=0.8)
    ax.set_xlabel("Share of screened sensors tested")
    ax.set_ylabel("Share of good sensors found")
    ax.set_aspect("equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6)
    panel_label(ax, "b", x=-0.26)
    print(f"[fig5b] screened set {len(s2)}: good {g2.sum()}, failed {s2.failed.sum()}")
    fig.savefig(FIG / "fig5_screening.pdf")
    plt.close(fig)


def _screened(s):
    risk = pd.read_csv(RESULTS / "failure_screen" / "failure_screen_risk.csv").set_index("sensor").risk
    r = s.sensor.map(risk)
    failed = s.failed.to_numpy()
    cut = np.sort(r[failed])[::-1][int(np.ceil(failure_screen.CATCH * failed.sum())) - 1]
    keep = (r < cut).to_numpy()
    s2 = s[keep].reset_index(drop=True)
    sem = {k: v[keep] for k, v in np.load(EXPLORE / "sensor_features.npz").items()}
    sets = {"SEM images": sem,
            "process settings": {"process": np.log10(s2[["ZnCl2_M", "current_uA", "time_s"]].to_numpy())},
            "baseline resistance": {"resistance": s2[["log_R"]].to_numpy()}}
    return s2, sets, keep


def fig_replicates():
    rep = pd.read_csv(RESULTS / "replicate_holdout" / "replicate_workflow.csv").sort_values("sem_pred_snr")
    fig, ax = plt.subplots(figsize=(SINGLE, 2.3))
    x = np.arange(len(rep))
    ax.scatter(x, rep.original_snr, s=22, color=MUTED, edgecolor="white", linewidth=0.6, label="Original device", zorder=3)
    ax.scatter(x, rep.measured_snr, s=26, color=BLUE, edgecolor="white", linewidth=0.6, label="Replicate device", zorder=4)
    for xi, (o, m) in enumerate(zip(rep.original_snr, rep.measured_snr)):
        ax.plot([xi, xi], [o, m], color=GRID, lw=1.2, zorder=2)
    first = rep.measured_snr_1st_test
    ax.scatter(x[first.notna()], first[first.notna()], s=22, marker="D", facecolor="white", edgecolor=BLUE, lw=1,
               label="Replicate, first test", zorder=4)
    ax.axhline(25, color=YELLOW, lw=1, ls="--")
    ax.text(len(rep) - 0.6, 26.5, "SNR 25", color=INK2, fontsize=6, ha="right")
    ax.set_yscale("log")
    ax.set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_ylim(12, 600)
    names = [n.replace("MZnCl2", " M\n").replace("-", " ", 1).replace("-", ", ").replace("uA", " µA").replace("mA", " mA")
             for n in rep.sensor]
    ax.set_xticks(x, [f"{nm}\npred. {p:.1f}" for nm, p in zip(names, rep.sem_pred_snr)], fontsize=6)
    ax.set_xlabel("Replicate recipe, ordered by SEM-predicted SNR")
    ax.set_ylabel("Measured SNR")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=6)
    fig.savefig(FIG / "fig6_replicates.pdf")
    plt.close(fig)
    print("[fig6]\n" + rep[["sensor", "sem_pred_snr", "measured_snr", "original_snr", "passes_screen", "gas_test"]].round(2).to_string())


def main():
    FIG.mkdir(exist_ok=True)
    s = load_sensors()
    features = dict(np.load(EXPLORE / "sensor_features.npz"))
    fig_landscape(s)
    fig_sem(s)
    fig_ranking(s, features)
    fig_screen(s, features)
    fig_replicates()


if __name__ == "__main__":
    main()
