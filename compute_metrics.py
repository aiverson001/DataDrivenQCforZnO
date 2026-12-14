"""Per-response metrics for the acetone gas-sensing signals in Sensor_Signals/.

Run:  python compute_metrics.py
Output: sensor_metrics.xlsx (next to this script). Definitions are on its README sheet.
"""
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HERE = Path(__file__).parent
SIGNAL_DIR = HERE / "Sensor_Signals"
OUTPUT = HERE / "sensor_metrics.xlsx"

ON_THRESHOLD_PPM = 0.05   # half the lowest setpoint; rejects the 0.001-0.002 ppm MFC tail after shut-off
BASELINE_WINDOW_S = 30    # end of the gas-off period immediately before gas-on
PEAK_LAG_S = 15           # peak search continues this long past valve-off (transport lag)
SMOOTH_WINDOW_S = 5       # rolling median applied before peak search only
PLATEAU_WINDOW_S = 20     # end of gas-on, used only to decide the file's response direction
SNR_DETECT = 3            # response counts as detected at or above this SNR
SPIKE_PASSES = ((11, 4), (25, 5))  # Hampel (window s, threshold in robust SDs); both far under a pulse
SPIKE_FLOOR_SCALE = 0.6   # noise floor as a share of the sample-to-sample scatter; holds up on
                          # staircase signals, where the local MAD collapses towards zero
STEP_RATIO = 40           # 2-sample jump over the local median sample-to-sample change
STEP_LOCAL_S = 25         # span of that local median
DROPOUT_MAX_S = 500       # a down step and a matching up step closer than this are one dropout
DROPOUT_MIN_REL = 0.2     # dropout depth, as a fraction of the cycle's median R
DROPOUT_SETTLE_S = 20     # also masked after contact returns
SHIFT_MIN_REL = 0.0005    # smallest level step corrected, as a fraction of the cycle's median R
SHIFT_GAS_GUARD_S = 5     # steps this close to a gas edge may be response, so are never corrected
SHIFT_QUIET_S = 100       # steps this close to a burst are not corrected
SHIFT_NOISE_RATIO = 3     # noise either side of a corrected step must agree within this factor
SHIFT_MIN_NOISE = 20      # smallest level step corrected, in sample-to-sample noise
BURST_WINDOW_S = 15       # span of the roughness measure
BURST_RATIO = 8           # roughness over the cycle's median roughness that marks a burst
BURST_PAD_S = 10          # burst mask is widened by this much
BASELINE_GAP_MAX = 0.1    # masked share between two baseline points above which they are not joined
SPIKE_DENSE_SHARE = 0.05  # outliers this common are the sensor's noise, not spikes: filter skipped
RAIL_MIN_SAMPLES = 10     # this many samples at the file's ceiling is instrument clipping
RAIL_TOLERANCE = 1e-3     # relative width of that ceiling; the rail itself jitters
RAIL_MIN_HEIGHT = 1.2     # a ceiling sits at least this far above the file's median R
MIN_VALID_FRACTION = 0.5  # below this valid share of a window, the response gets no metrics
GAS_LOCK_MIN = 0.8        # share of plateau shifts that must agree in sign for a real gas response
FLOW_TO_PPM = 1 / 50      # 10 ppm source into 500 ml/min total; verified against every populated row

N_CYCLES = 3
LEVELS_PPM = [round(0.1 * i, 1) for i in range(1, 11)]

# Responses excluded from the summaries. Still listed on the Responses sheet.
EXCLUDED_CYCLES = {
    ("0.2MZnCl2-100uA-10s", 3): "Cycle 3 is an exact copy (t and R) of 0.2MZnCl2-100uA-30s cycle 3; "
                                "R steps -81% at the join",
}


def read_signal(path):
    """Load the main sheet (first sheet, first seven columns) as a clean time-sorted frame."""
    raw = pd.read_excel(path, sheet_name=0, header=None, usecols=range(7))
    df = raw.iloc[1:].copy()
    df.columns = ["loop", "t", "R", "O2", "N2", "flow", "ppm"]
    for col in ["t", "R", "O2", "N2", "flow", "ppm"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    notes = []
    df = df.dropna(subset=["t", "R", "flow"])  # side tables leave blank rows below the main table
    sentinels = int((df.t <= 0).sum())
    if sentinels:
        notes.append(f"Dropped {sentinels} end-of-file row(s) with t=0, R=0")
    df = df[df.t > 0]
    blanks = int(df.ppm.isna().sum())
    if blanks:
        notes.append(f"Rebuilt {blanks} blank Acetone ppm cell(s) from flow/50")
        df["ppm"] = df.ppm.fillna(df.flow * FLOW_TO_PPM)
    reversed_steps = int((np.diff(df.t) <= 0).sum())
    if reversed_steps:
        notes.append(f"Sorted {reversed_steps} out-of-order timestamp(s)")
        df = df.sort_values("t", kind="stable")
    return df.reset_index(drop=True), notes


def find_pulses(df):
    """Return (first, last) row index of each continuous gas-on run."""
    on = (df.ppm >= ON_THRESHOLD_PPM).to_numpy()
    edges = np.flatnonzero(np.diff(on.astype(int))) + 1
    runs = np.split(np.arange(len(df)), edges)
    return [(r[0], r[-1]) for r in runs if on[r[0]]]


def rail_mask(R):
    """Flag long runs at the file's ceiling (instrument clipping)."""
    mask = np.zeros(len(R), bool)
    if R.max() < RAIL_MIN_HEIGHT * np.median(R):
        return mask
    hits = np.flatnonzero(R >= R.max() * (1 - RAIL_TOLERANCE))
    for run in np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1):
        if len(run) >= RAIL_MIN_SAMPLES:
            mask[run] = True
    return mask


def hampel(R, window, k):
    """Replace outliers with the rolling median. Returns the signal and the outlier mask."""
    floor = SPIKE_FLOOR_SCALE * 1.4826 * np.median(np.abs(np.diff(R))) / np.sqrt(2)
    s = pd.Series(R)
    med = s.rolling(window, center=True, min_periods=3).median()
    deviation = (s - med).abs()
    mad = 1.4826 * deviation.rolling(window, center=True, min_periods=3).median()
    outlier = (deviation > k * np.maximum(mad, floor)).to_numpy()
    return np.where(outlier, med, R), outlier


def find_steps(t, y, n, gas_edges):
    """Locate single-sample level changes, which a real sensor response never produces."""
    local = pd.Series(np.abs(np.diff(y))).rolling(n(STEP_LOCAL_S), center=True, min_periods=5).median()
    jump = np.r_[0, np.abs(y[2:] - y[:-2])]
    ratio = jump / np.maximum(local.to_numpy(), 1e-9 * np.median(np.abs(y)))
    hits = np.flatnonzero(ratio > STEP_RATIO)
    steps = []
    if len(hits) == 0:
        return steps
    for group in np.split(hits, np.flatnonzero(np.diff(hits) > 3) + 1):
        i = group[np.argmax(ratio[group])]
        if i + 6 >= len(y):
            continue
        before = np.median(y[max(0, i - n(15)):max(1, i - 1)])
        steps.append({
            "i": i,
            "t": t[i],
            "size": np.median(y[i + 3:i + 3 + n(15)]) - before,
            "held": np.median(y[i + 3:i + 3 + n(60)]) - before,
            "gas_distance": np.min(np.abs(gas_edges - t[i])),
        })
    return steps


def find_dropouts(steps, level):
    """Pair a step with the opposite step that undoes it. Returns (pairs, unpaired steps)."""
    pairs, rest, skip = [], [], False
    for a, b in zip(steps, steps[1:] + [None]):
        if skip:
            skip = False
            continue
        matched = (b is not None
                   and a["size"] * b["size"] < 0
                   and b["t"] - a["t"] < DROPOUT_MAX_S
                   and abs(a["size"]) > DROPOUT_MIN_REL * level
                   and abs(a["size"] + b["size"]) < 0.5 * max(abs(a["size"]), abs(b["size"])))
        if matched:
            pairs.append((a["i"], b["i"]))
            skip = True
        else:
            rest.append(a)
    return pairs, rest


def burst_mask(y, n, step_samples):
    """Flag stretches much rougher than the rest of the cycle. Relative, as noise scales with R."""
    diffs = np.diff(y)
    diffs[[i for i in step_samples if i < len(diffs)]] = np.nan
    window = n(BURST_WINDOW_S)
    level = pd.Series(y).rolling(window, center=True, min_periods=3).median().abs().to_numpy()
    rough = pd.Series(diffs).rolling(window, center=True, min_periods=5).std().to_numpy()
    rough = np.r_[rough, rough[-1]] / level
    burst = pd.Series(rough > BURST_RATIO * np.nanmedian(rough))
    return burst.rolling(n(BURST_PAD_S), center=True, min_periods=1).max().to_numpy().astype(bool)


def is_level_shift(step, t, y, n, burst, level):
    """True for an isolated step that holds, in quiet signal, away from any gas edge."""
    i = step["i"]
    near = (t >= step["t"] - SHIFT_QUIET_S) & (t <= step["t"] + SHIFT_QUIET_S)
    noise_before = np.median(np.abs(np.diff(y[max(0, i - n(60)):i])))
    noise_after = np.median(np.abs(np.diff(y[i + 3:i + 3 + n(60)])))
    noise_ratio = max(noise_before, noise_after) / max(min(noise_before, noise_after), 1e-12)
    return (abs(step["size"]) > SHIFT_MIN_REL * level
            and abs(step["held"]) > 0.7 * abs(step["size"])
            and abs(step["size"]) > SHIFT_MIN_NOISE * noise_before
            and step["gas_distance"] > SHIFT_GAS_GUARD_S
            and noise_ratio < SHIFT_NOISE_RATIO
            and not burst[near].any())


def clean_cycle(t, R, rail, gas_edges, despike=True):
    """Remove spikes, dropouts, bursts and level steps from one cycle. Masked samples are NaN."""
    dt = np.median(np.diff(t))
    n = lambda seconds: max(3, int(round(seconds / dt)))
    level = np.median(np.abs(R))

    y, spikes = R.copy(), np.zeros(len(R), bool)
    if despike:
        for seconds, k in SPIKE_PASSES:
            y, outlier = hampel(y, n(seconds) | 1, k)
            spikes |= outlier
    steps = find_steps(t, y, n, gas_edges)
    dropouts, unpaired = find_dropouts(steps, level)
    burst = burst_mask(y, n, [s["i"] for s in steps])

    mask = rail | burst
    for first, last in dropouts:
        mask[max(0, first - 2):last + n(DROPOUT_SETTLE_S)] = True

    # More than one candidate means the cycle is hopping between levels, not a single contact event.
    candidates = [s for s in unpaired if is_level_shift(s, t, y, n, burst, level)]
    shifts = 0
    if len(candidates) == 1:
        y[candidates[0]["i"] + 1:] -= candidates[0]["size"]
        shifts = 1

    y[mask] = np.nan
    return y, {"spikes": int(spikes.sum()), "dropouts": len(dropouts), "level_shifts": shifts,
               "masked": int(mask.sum())}


def preprocess(df, pulses):
    """Clean R cycle by cycle, so a fault in one cycle sets no reference for another."""
    t, R = df.t.to_numpy(), df.R.to_numpy()
    gas_edges = t[[i for pulse in pulses for i in pulse]]
    rail = rail_mask(R)
    edges = [0, *df.index[df.loop.notna()], len(df)]

    def clean_all(despike):
        clean = np.full(len(R), np.nan)
        totals = {"spikes": 0, "dropouts": 0, "level_shifts": 0, "masked": 0}
        for first, last in zip(edges, edges[1:]):
            clean[first:last], stats = clean_cycle(t[first:last], R[first:last], rail[first:last],
                                                   gas_edges, despike)
            for key, value in stats.items():
                totals[key] += value
        return clean, totals

    clean, totals = clean_all(despike=True)
    dense_share = totals["spikes"] / len(R)
    if dense_share > SPIKE_DENSE_SHARE:
        clean, totals = clean_all(despike=False)
    totals["dense_share"] = dense_share if dense_share > SPIKE_DENSE_SHARE else 0
    return clean, baseline_curve(t, clean, pulses, edges), totals


def baseline_stats(t, y, t_on):
    """Median baseline and linearly detrended noise over the valid part of the pre-gas window."""
    win = (t >= t_on - BASELINE_WINDOW_S) & (t < t_on)
    valid = win & np.isfinite(y)
    if valid.sum() < max(5, MIN_VALID_FRACTION * win.sum()):
        return np.nan, np.nan, int(valid.sum())
    x, values = t[valid] - t_on, y[valid]
    residual = values - np.polyval(np.polyfit(x, values, 1), x)
    return np.median(values), residual.std(ddof=2), int(valid.sum())


def baseline_curve(t, y, pulses, edges):
    """Drift baseline for each cycle: straight lines through its pre-gas baseline points."""
    curve = np.full(len(t), np.nan)
    for first, last in zip(edges, edges[1:]):
        anchor_t, anchor_R = [], []
        for on, _ in pulses:
            if first <= on < last:
                base = baseline_stats(t, y, t[on])[0]
                if np.isfinite(base):
                    anchor_t.append(t[on])
                    anchor_R.append(base)
        tail = np.flatnonzero(np.isfinite(y[first:last]))
        if len(tail):
            end = first + tail[-1]
            recent = (t >= t[end] - BASELINE_WINDOW_S) & (t <= t[end])
            anchor_t.append(t[end])
            anchor_R.append(np.nanmedian(y[recent]))
        if not anchor_t:
            continue
        curve[first:last] = np.interp(t[first:last], anchor_t, anchor_R)
        # Across a fault the next point belongs to a different state, so hold the last good one.
        for left, right, value in zip(anchor_t, anchor_t[1:], anchor_R):
            span = first + np.flatnonzero((t[first:last] >= left) & (t[first:last] < right))
            masked = np.isnan(y[span])
            if masked.mean() > BASELINE_GAP_MAX:
                gap = np.argmax(masked)
                curve[span[:gap]] = value
                curve[span[gap:]] = np.nan
    return curve


def response_direction(t, signal, pulses):
    """Response sign from the median plateau shift, and the share of pulses that agree with it."""
    shifts = []
    for _, last in pulses:
        plateau = (t >= t[last] - PLATEAU_WINDOW_S) & (t <= t[last])
        if np.isfinite(signal[plateau]).any():
            shifts.append(np.nanmedian(signal[plateau]))
    shifts = np.array(shifts)
    direction = -1 if np.median(shifts) < 0 else 1
    return direction, float((direction * shifts > 0).mean())


def analyse_file(path):
    name = path.stem
    df, notes = read_signal(path)
    t, R = df.t.to_numpy(), df.R.to_numpy()
    pulses = find_pulses(df)

    expected = LEVELS_PPM * N_CYCLES
    observed = [round(float(df.ppm.iloc[a:b + 1].median()), 1) for a, b in pulses]
    cycles_ok = observed == expected
    if not cycles_ok:
        notes.append(f"Unexpected pulse sequence: {observed}")

    clean, baseline, cleaning = preprocess(df, pulses)
    signal = clean - baseline  # shift from the drift baseline
    series = pd.Series(signal, index=pd.to_timedelta(t, unit="s"))
    smooth = series.rolling(f"{SMOOTH_WINDOW_S}s", center=True, min_periods=1).median().to_numpy()
    direction, sign_agreement = response_direction(t, signal, pulses)
    gas_locked = sign_agreement >= GAS_LOCK_MIN

    rows = []
    for i, (first, last) in enumerate(pulses):
        t_on, t_off = t[first], t[last]
        t_end = t[pulses[i + 1][0]] if i + 1 < len(pulses) else t[-1]
        base, noise, n_base = baseline_stats(t, clean, t_on)

        win = np.flatnonzero((t >= t_on) & (t <= t_off + PEAK_LAG_S))
        gas_valid = np.isfinite(signal[win]).mean()
        invalid = ""
        if not np.isfinite(base):
            invalid = "baseline window masked"
        elif gas_valid < MIN_VALID_FRACTION:
            invalid = "gas-on window masked"

        delta = peak = r90 = snr = t_peak = np.nan
        if not invalid:
            k = win[np.nanargmax(direction * smooth[win])]
            delta = smooth[k]
            peak = base + delta
            r90 = base + 0.9 * delta
            snr = abs(delta) / noise
            t_peak = t[k] - t_on

        cycle = i // len(LEVELS_PPM) + 1
        excluded = EXCLUDED_CYCLES.get((name, cycle), "")
        rows.append({
            "file": name,
            "cycle": cycle,
            "response": i + 1,
            "acetone_ppm": observed[i],
            "t_gas_on_s": t_on,
            "t_gas_off_s": t_off,
            "t_response_end_s": t_end,
            "gas_on_duration_s": t_off - t_on,
            "gas_off_duration_s": t_end - t_off,
            "baseline_R_ohm": base,
            "noise_std_ohm": noise,
            "baseline_samples": n_base,
            "gas_window_valid_fraction": gas_valid,
            "peak_R_ohm": peak,
            "t_peak_after_gas_on_s": t_peak,
            "peak_delta_R_ohm": delta,
            "SNR": snr,
            "R90_ohm": r90,
            "relative_response_90_pct": 0.9 * delta / base * 100,
            "relative_response_peak_pct": delta / base * 100,
            "detected": bool(snr >= SNR_DETECT and gas_locked),
            "gas_locked": gas_locked,
            "invalid_reason": invalid,
            "excluded_reason": excluded,
        })

    if cleaning["dense_share"]:
        notes.append(f"Spike filter skipped: {cleaning['dense_share']:.0%} of samples flagged, which is "
                     "the sensor's own switching noise, not isolated spikes")
    if cleaning["dropouts"]:
        notes.append(f"Masked {cleaning['dropouts']} contact dropout(s)")
    if cleaning["level_shifts"]:
        notes.append(f"Removed {cleaning['level_shifts']} level step(s)")
    lost = sum(1 for row in rows if row["invalid_reason"])
    if lost:
        notes.append(f"{lost} of {len(rows)} responses have no metrics: window masked")
    if not gas_locked:
        notes.append(f"No gas-locked response: plateau shifts agree in sign on {sign_agreement:.0%} of pulses")

    m = re.fullmatch(r"([\d.]+)MZnCl2-(\d+)(uA|mA)-(\d+)s", name)
    current_uA = int(m[2]) * (1000 if m[3] == "mA" else 1)
    meta = {
        "file": name,
        "ZnCl2_M": float(m[1]),
        "current_uA": current_uA,
        "time_s": int(m[4]),
        "samples": len(df),
        "responses": len(pulses),
        "complete_cycles": N_CYCLES if cycles_ok else 0,
        "direction": "decrease" if direction < 0 else "increase",
        "plateau_sign_agreement": sign_agreement,
        "gas_locked": gas_locked,
        "spikes_replaced": cleaning["spikes"],
        "dropouts": cleaning["dropouts"],
        "level_shifts_removed": cleaning["level_shifts"],
        "masked_pct": 100 * cleaning["masked"] / len(df),
    }
    return meta, rows, notes


def summarise(responses, meta):
    used = responses[responses.excluded_reason == ""]
    grouped = used.groupby("file")
    summary = meta.set_index("file")
    summary["median_baseline_R_ohm"] = grouped.baseline_R_ohm.median()
    summary["median_noise_std_ohm"] = grouped.noise_std_ohm.median()
    summary["responses_used"] = grouped.SNR.count()
    summary["responses_detected"] = grouped.detected.sum()
    summary["median_SNR"] = grouped.SNR.median()
    for ppm in (0.1, 0.5, 1.0):
        level = used[used.acetone_ppm == ppm].groupby("file")
        summary[f"mean_RR90_pct_{ppm}ppm"] = level.relative_response_90_pct.mean()
    summary["ppm_vs_RR90_spearman"] = grouped.apply(
        lambda g: g.acetone_ppm.rank().corr(g.relative_response_90_pct.abs().rank()),
        include_groups=False,
    )
    return summary.reset_index()


def by_concentration(responses):
    used = responses[responses.excluded_reason == ""]
    return (used.groupby(["file", "acetone_ppm"])
            .agg(cycles=("cycle", "size"),
                 mean_baseline_R_ohm=("baseline_R_ohm", "mean"),
                 mean_SNR=("SNR", "mean"),
                 mean_R90_ohm=("R90_ohm", "mean"),
                 mean_RR90_pct=("relative_response_90_pct", "mean"),
                 sd_RR90_pct=("relative_response_90_pct", "std"))
            .reset_index())


README = [
    ("Sheets", None),
    ("Responses", "One row per response: 72 files x 30 responses = 2160 rows."),
    ("By concentration", "Each file and ppm level, averaged over its cycles (excluded cycles left out)."),
    ("File summary", "One row per file, sorted as the files are named (excluded cycles left out)."),
    ("Data issues", "Every repair, exclusion and data loss, by file."),
    ("", None),
    ("Segmentation", None),
    ("Gas on", f"Acetone ppm >= {ON_THRESHOLD_PPM}. A literal non-zero test fails: the flow controller "
               "leaves a 0.001-0.002 ppm tail after shut-off, giving 55-88 runs per file instead of 30."),
    ("Response", "A gas-on run plus the gas-off period up to the next gas-on (or end of file)."),
    ("Cycle", "Ten responses, 0.1 to 1.0 ppm in 0.1 steps. Checked for all three cycles in every file."),
    ("", None),
    ("Preprocessing (same rules for every file, each cycle separately)", None),
    ("Rail clipping", "Runs at the file's extreme value are masked (seen at about 8.7 kOhm)."),
    ("Spikes", "Hampel filter, two passes; outliers replaced by the local median. Skipped for a file "
               f"where over {SPIKE_DENSE_SHARE:.0%} of samples are flagged, since that is real sensor "
               "noise and must stay in the SNR."),
    ("Contact dropouts", f"A step and the opposite step that undoes it, within {DROPOUT_MAX_S} s and deeper "
                         f"than {DROPOUT_MIN_REL:.0%} of R, are masked, plus {DROPOUT_SETTLE_S} s after."),
    ("Bursts", f"Stretches over {BURST_RATIO}x rougher than the cycle's median roughness are masked."),
    ("Level steps", "A single held step in quiet signal, away from gas edges, is subtracted. Never "
                    "applied when a cycle has several steps, since that is mode hopping."),
    ("Masked data", "Never interpolated into a measurement. A response with under "
                    f"{MIN_VALID_FRACTION:.0%} valid data in its baseline or gas window has no metrics "
                    "(see invalid_reason): a gas pulse during a dropout was not measured."),
    ("Drift baseline", "Within a cycle, straight lines through the pre-gas baselines. Peak shift is "
                       "measured from this line, not from the fixed pre-gas value."),
    ("", None),
    ("Metrics (per response)", None),
    ("baseline_R_ohm", f"Median preprocessed R over the last {BASELINE_WINDOW_S} s before gas-on."),
    ("noise_std_ohm", "Std of preprocessed R in the same window after removing a linear fit."),
    ("peak_delta_R_ohm", f"Largest shift from the drift baseline (after a {SMOOTH_WINDOW_S} s rolling "
                         f"median) from gas-on to {PEAK_LAG_S} s past valve-off, in the file's direction."),
    ("peak_R_ohm", "baseline_R + peak_delta_R."),
    ("SNR", "|peak_delta_R| / noise_std (linear, not dB). Only meaningful when gas_locked is TRUE: "
            "a quiet pre-gas window followed by unrelated wander gives a high SNR with no response."),
    ("R90_ohm", "baseline_R + 0.9 x peak_delta_R: the 90% point of the response amplitude."),
    ("relative_response_90_pct", "0.9 x peak_delta_R / baseline_R x 100. Negative when R falls."),
    ("relative_response_peak_pct", "peak_delta_R / baseline_R x 100."),
    ("gas_locked", f"TRUE when at least {GAS_LOCK_MIN:.0%} of a file's plateau shifts (last "
                   f"{PLATEAU_WINDOW_S} s of gas-on, from the drift baseline) share one sign."),
    ("detected", f"SNR >= {SNR_DETECT} and gas_locked."),
    ("direction", "File summary: sign of the median plateau shift. Not meaningful without gas_locked."),
    ("ppm_vs_RR90_spearman", "File summary: rank correlation of |RR90| with ppm across its responses."),
]


def format_sheet(ws):
    header_fill = PatternFill("solid", fgColor="DDE5EE")
    for cell in ws[1]:
        cell.font = Font(name="Arial", bold=True, size=10)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    headers = [cell.value for cell in ws[1]]
    for row in ws.iter_rows(min_row=2):
        for cell, header in zip(row, headers):
            cell.font = Font(name="Arial", size=10)
            if header.endswith("_s"):
                cell.number_format = "0.0"
            elif isinstance(cell.value, float):
                cell.number_format = "0.000" if abs(cell.value) < 1000 else "0.000E+00"
    for i, col in enumerate(ws.columns, 1):
        width = max(len(str(c.value)) for c in list(col)[:50] if c.value is not None)
        ws.column_dimensions[get_column_letter(i)].width = min(max(10, width + 2), 40)
    ws.row_dimensions[1].height = 42
    ws.freeze_panes = "B2"
    ws.auto_filter.ref = ws.dimensions


def write_readme(ws):
    for r, (key, text) in enumerate(README, 1):
        ws.cell(r, 1, key).font = Font(name="Arial", size=10, bold=True)
        cell = ws.cell(r, 2, text)
        cell.font = Font(name="Arial", size=10)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 110


def main():
    files = sorted(SIGNAL_DIR.glob("*.xlsx"))
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(analyse_file, files))

    meta = pd.DataFrame([r[0] for r in results])
    responses = pd.DataFrame([row for r in results for row in r[1]])
    issues = [(r[0]["file"], note) for r in results for note in r[2]]
    issues += [(f, f"Cycle {c} excluded from summaries: {why}") for (f, c), why in EXCLUDED_CYCLES.items()]
    issues = pd.DataFrame(sorted(issues), columns=["file", "issue"])

    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as xl:
        pd.DataFrame().to_excel(xl, sheet_name="README")
        responses.to_excel(xl, sheet_name="Responses", index=False)
        by_concentration(responses).to_excel(xl, sheet_name="By concentration", index=False)
        summarise(responses, meta).to_excel(xl, sheet_name="File summary", index=False)
        issues.to_excel(xl, sheet_name="Data issues", index=False)
        write_readme(xl.sheets["README"])
        for name, ws in xl.sheets.items():
            if name != "README":
                format_sheet(ws)
    print(f"{len(files)} files, {len(responses)} responses -> {OUTPUT}")


if __name__ == "__main__":
    main()
