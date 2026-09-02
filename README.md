# ppg-hr-benchmark

A reproducible benchmark for wrist-PPG heart-rate estimation during motion.

Optical heart-rate sensors work well at rest and badly when you move. Arm
swing modulates the light path at roughly the cadence of walking or running,
which lands inside the plausible heart-rate band and is frequently stronger
than the pulse itself. Separating the two is the central problem in
consumer wearables, and it has a clean ground truth: simultaneous chest ECG.

This repo builds up from the naive method to methods that use the
accelerometer, measuring each one honestly on the same windows.

## Dataset

[PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia) — 15 subjects,
wrist PPG and accelerometer from an Empatica E4, chest ECG from a RespiBAN,
recorded during real daily activities (sitting, stairs, table soccer,
cycling, driving, lunch, walking, working). Freely downloadable, no data
use agreement.

```bash
python scripts/download_dalia.py
```

The archive is ~1.6 GB and unpacks to `data/raw/`, which is gitignored.

**The UCI mirror is unreliable for a file this size.** It drops the
connection at random points and does not support resume, so an
interrupted transfer restarts from zero. If the script keeps failing,
download the zip in a browser — which handles these drops far better —
save it to `data/raw/ppg_dalia.zip`, and re-run the script: it will
verify and unpack the existing file without downloading again.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

## The first result

```bash
.venv/bin/python scripts/first_plot.py --subject S1 --compare
```

Writes a figure to `figures/` and prints MAE overall, at rest, in motion,
and per activity. `--compare` overlays the accelerometer-informed
estimate on the baseline.

If the archive was downloaded separately, point the loader at it:

```bash
PPG_HR_DATA=/path/to/extracted .venv/bin/python scripts/benchmark.py
```

## Protocol

Estimates are made on 8-second windows hopping every 2 seconds, matching
the dataset's own labelling. The metric is mean absolute error in bpm,
reported separately for stationary and motion-heavy activities — a single
pooled number hides exactly the failure this project is about.

## Methods

| method | status |
| --- | --- |
| bandpass + FFT dominant peak | implemented (`src/ppg_hr/baseline.py`) |
| accelerometer-informed spectral notching (TROIKA-style) | implemented (`src/ppg_hr/accel.py`) |
| streaming / fixed-memory reference implementation | implemented (`src/ppg_hr/streaming.py`) |

## Roadmap

1. Baseline, and a plot that shows it failing.
2. Use the accelerometer to suppress motion frequencies before picking a peak.
   Reference: Zhang, Pi & Liu, *TROIKA: A General Framework for Heart Rate
   Monitoring Using Wrist-Type Photoplethysmographic Signals During Intensive
   Physical Exercise*, IEEE TBME 2015.
3. Evaluate across all 15 subjects, with per-activity breakdowns.
4. Constrain the winning method to embedded limits: streaming input, fixed
   memory, no whole-array numpy. Measure and document the cost.
5. Port to an nRF52840 DK with a MAX30102 PPG breakout, running Zephyr.

## Layout

```
src/ppg_hr/     data loading, estimators, metrics
scripts/        download and analysis entry points
data/raw/       dataset (gitignored)
figures/        generated plots (gitignored)
```
