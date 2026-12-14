"""One PNG per sensor in signal_plots/: its three cycles stacked, with each cycle's mean SNR.

Each panel shows the raw signal, the preprocessed signal the metrics use, and the drift baseline.

Run after compute_metrics.py:  python plot_signals.py
Requires matplotlib, which compute_metrics.py does not.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import EngFormatter

from compute_metrics import N_CYCLES, OUTPUT, SIGNAL_DIR, find_pulses, preprocess, read_signal

PLOT_DIR = Path(__file__).parent / "signal_plots"

TRACE = "#1F5FA8"
RAW = "#B8BEC7"
BASELINE = "#C2571A"
GAS_ON = "#E6E9ED"
INK = "#2B2F36"
MUTED = "#6B7280"


def plot_file(args):
    name, responses = args
    df, _ = read_signal(SIGNAL_DIR / f"{name}.xlsx")
    clean, baseline, _ = preprocess(df, find_pulses(df))

    fig, axes = plt.subplots(N_CYCLES, 1, figsize=(11, 9), sharex=True, layout="constrained")
    fig.suptitle(name, fontsize=14, fontweight="bold", color=INK)
    fig.legend(handles=[Line2D([], [], color=RAW, lw=1, label="Raw"),
                        Line2D([], [], color=TRACE, lw=1, label="Preprocessed"),
                        Line2D([], [], color=BASELINE, lw=1, ls="--", label="Baseline")],
               loc="upper right", ncols=3, fontsize=8, frameon=False, labelcolor=MUTED)

    edges = [0, *df.index[df.loop.notna()], len(df)]  # the logged loop markers split the cycles
    for i, (ax, (cycle, group)) in enumerate(zip(axes, responses.groupby("cycle"))):
        t0 = group.t_gas_on_s.iloc[0]
        span = slice(edges[i], edges[i + 1])
        x = df.t.to_numpy()[span] - t0
        y = clean[span]
        ax.plot(x, df.R.to_numpy()[span], color=RAW, lw=0.6, zorder=2)
        ax.plot(x, y, color=TRACE, lw=0.8, zorder=3)
        ax.plot(x, np.where(np.isfinite(y), baseline[span], np.nan), color=BASELINE, lw=0.9, ls="--", zorder=4)

        low, high = np.nanmin(y), np.nanmax(y)  # scaled to the clean trace, so raw faults run off-axis
        ax.set_ylim(low - 0.08 * (high - low), high + 0.08 * (high - low))

        for row in group.itertuples():
            start, stop = row.t_gas_on_s - t0, row.t_gas_off_s - t0
            ax.axvspan(start, stop, color=GAS_ON, lw=0, zorder=1)
            ax.text((start + stop) / 2, 1.01, f"{row.acetone_ppm:.1f}", ha="center", va="bottom",
                    fontsize=7.5, color=MUTED, transform=ax.get_xaxis_transform())

        title = f"Cycle {cycle}   |   mean SNR = {group.SNR.mean():.1f}   ({group.SNR.count()}/10 responses)"
        if not group.gas_locked.iloc[0]:
            title += "   |   no gas-locked response"
        if isinstance(group.excluded_reason.iloc[0], str):
            title += "   |   copied data, excluded from summaries"
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=16)
        ax.set_ylabel("Resistance", fontsize=9, color=MUTED)
        ax.yaxis.set_major_formatter(EngFormatter(unit="Ω"))
        ax.tick_params(labelsize=8, colors=MUTED, length=3)
        ax.grid(axis="y", color="#ECEEF1", lw=0.6, zorder=0)
        ax.margins(x=0.005)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#C5CAD1")

    axes[-1].set_xlabel("Time from first gas-on of the cycle (s).  "
                        "Grey bands: gas on, labelled with acetone ppm. Gaps: masked data.", fontsize=9, color=MUTED)
    fig.savefig(PLOT_DIR / f"{name}.png", dpi=150)
    plt.close(fig)
    return name


def main():
    responses = pd.read_excel(OUTPUT, sheet_name="Responses")
    PLOT_DIR.mkdir(exist_ok=True)
    with ProcessPoolExecutor() as pool:
        done = list(pool.map(plot_file, responses.groupby("file")))
    print(f"{len(done)} plots -> {PLOT_DIR}")


if __name__ == "__main__":
    main()
