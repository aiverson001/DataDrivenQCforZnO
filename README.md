# Code release

Analysis code for "Data-driven quality control of electrodeposited ZnO gas sensors through electrical screening and process-informed test prioritisation".

## Data layout
`sensor_metrics.xlsx` includes preliminary sensor metrics and labels for later study, set a copy aside for reference if you wanted to generate your own.

Scripts find their data relative to their own folder. Place these next to the scripts:

- `Sensor_Signals/` — gas-sensing recordings (https://hdl.handle.net/2123/35148)
- `failed_sensor_plots/`, `good_sensor_plots/` — visual grades (one plot per sensor, by folder)

Raw SEM TIFFs are read from absolute paths set at the top of three scripts; edit them to your copy:
`build_sem_dataset.py` (`SOURCE`, 500x), `explore_magnification.py` (`SOURCE`, 2,500–20,000x),
`replicate_analysis.py` (`SOURCE`, replicate sensors).

Outputs go to `sensor_metrics.xlsx`, `sem_500x_dataset/`, `sem_highmag_dataset/`, `sem_replicate_dataset/` and `cnn_results/`.

## Run order

| Step | Script | Paper |
|---|---|---|
| 1 | `compute_metrics.py` | SNR, RR90, baseline resistance per response (§2.5) |
| 2 | `plot_signals.py` | response plots (SI Figs. S4–S147) |
| 3 | `build_sem_dataset.py` | 500x patches, labels, sensor-level folds (§2.6–2.7) |
| 4 | `add_label_sheet.py` | Labels sheet: grades, ultra-good |
| 5 | `explore_features.py` | fixed image features, label repeatability (§3.2) |
| 6 | `explore_process.py` | process-setting models, factorial tests (§3.2) |
| 7 | `train_cnn.py`, `explore_cnn.py`, `explore_binary.py`, `explore_vit.py` | end-to-end and fixed-feature classifiers (§3.3, Table 2) |
| 8 | `explore_magnification.py` | higher magnification (Table 2) |
| 9 | `explore_controls.py` | image-level split, images encode settings and resistance (§3.3) |
| 10 | `explore_failed.py`, `explore_tiers.py`, `two_stage.py` | failure and grade from images (§3.2, §3.4) |
| 11 | `failure_screen.py`, `resistance_threshold.py` | failure screen (§3.4, Table 3) |
| 12 | `early_screen.py`, `screened_ranking.py` | SNR ranking and screened ranking (§3.5–3.6, Tables 3–4) |
| 13 | `session_check.py` | imaging-session controls (§3.5) |
| 14 | `bootstrap_ci.py` | device-level bootstrap confidence intervals |
| 15 | `replicate_analysis.py`, `replicate_holdout.py` | replicate sensors (§3.7, Table 5) |
| 16 | `manuscript/make_figures.py` | Figs. 2, 3, 4, 6, 7 and graphical abstract panel (written to `manuscript/figures/`); Fig. 1 is experimental data, Fig. 5 is drawn in LaTeX |

`sem_dataset.py` is a helper module used by `train_cnn.py`. `bootstrap_ci.py` must be run from this folder.

## Environment

Python 3.11; see `requirements.txt`. The CNN and ViT scripts use a CUDA GPU if available.
