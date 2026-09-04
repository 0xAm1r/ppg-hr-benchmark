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

The dataset's `transient` code (the hand-over between activities) is
reported as its own column rather than folded into rest. It is a
quarter of all windows on some subjects and carries several times the
error of real sitting, so counting it as rest inflated that column by
~3.4 bpm and understated how good the estimators are when still.

## Methods

| method | status |
| --- | --- |
| bandpass + FFT dominant peak | implemented (`src/ppg_hr/baseline.py`) |
| accelerometer-informed spectral notching (TROIKA-style) | implemented (`src/ppg_hr/accel.py`) |
| multi-hypothesis spectral peak tracking | implemented (`src/ppg_hr/tracking.py`) |
| streaming / fixed-memory reference implementation | implemented (`src/ppg_hr/streaming.py`) |

## Results

Mean MAE in bpm across all 15 subjects, 8 s windows hopping 2 s:

| method | overall | rest | transient | motion |
| --- | --- | --- | --- | --- |
| baseline | 17.81 | 11.74 | 21.76 | 30.55 |
| accel notching | 17.86 | 11.92 | 21.56 | 30.46 |
| tracking + accel prior | 17.90 | 12.44 | 22.11 | 28.49 |
| **tracking** | **16.43** | **11.08** | 20.31 | **27.55** |
| *oracle (ceiling)* | *3.28* | | | |

`python scripts/benchmark.py --method tracking --oracle`

### What the numbers say

**The pulse is usually present; the selection rule is what fails.** A
spectral peak within 5 bpm of the ECG truth exists in 75-91% of
windows, but is the *loudest* peak only 35-55% of the time under
motion. An oracle picking the best available peak each window scores
**3.28 bpm** against the baseline's 17.81. That gap is the whole
problem, and it is a selection problem, not a sensing one.

**Tracking captures about 10% of that headroom.** Continuity across
windows -- a heart rate cannot jump 60 bpm in 2 s -- beats the baseline
on 10 of 15 subjects overall and on 13 of 15 in motion. The largest
wins are S5 (41.7 -> 31.3) and S6 (24.5 -> 20.1); the largest loss is
S9 (24.3 -> 25.1).

**The accelerometer has now failed twice, in opposite directions.**
Notching (deleting motion frequencies) gained 0.09 bpm. Using the same
information as a soft penalty inside the tracker made things *worse*
than tracking alone (17.90 vs 16.43), losing on 5 of 6 subjects
sampled. Two opposite implementations of one idea both failing is
evidence against the premise, not against the code: on this dataset,
wrist ACC does not cleanly identify which spectral peak is the
artifact. Kept as `--method tracking-acc` so the ablation is
reproducible rather than asserted.

**Known weakness.** A sustained artifact louder than the pulse still
captures the tracker eventually, because confidence converges to a
multiple of per-window score. The fix -- crediting persistence over
amplitude -- costs accuracy on every real subject (overall MAE 18.1 ->
21.7 as the floor rises), so it is currently refused and documented in
`SURVIVAL_SCORE`. This says the confidence model needs rethinking, not
retuning.

## Roadmap

1. ~~Baseline, and a plot that shows it failing.~~
2. ~~Use the accelerometer to suppress motion frequencies before picking a
   peak.~~ Done, and it does not work -- see Results.
   Reference: Zhang, Pi & Liu, *TROIKA: A General Framework for Heart Rate
   Monitoring Using Wrist-Type Photoplethysmographic Signals During Intensive
   Physical Exercise*, IEEE TBME 2015.
3. ~~Evaluate across all 15 subjects, with per-activity breakdowns.~~
4. ~~Track spectral peaks across windows instead of deciding each one
   independently.~~ Done: 17.81 -> 16.43 overall, 30.55 -> 27.55 in motion.
5. Rework the confidence model so persistence and amplitude are not summed
   into one quantity -- the current weakness documented above.
6. Close more of the 3.28 bpm oracle gap. Tracking takes ~10% of it; the
   remaining 13 bpm is what a better selection rule is worth.
7. Constrain the winning method to embedded limits: streaming input, fixed
   memory, no whole-array numpy. Measure and document the cost.
8. Port to an nRF52840 DK with a MAX30102 PPG breakout, running Zephyr.
   Deferred until the algorithm settles: tracking changes the streaming
   estimator's state and memory profile, so porting now means porting twice.

## Layout

```
src/ppg_hr/     data loading, estimators, metrics
scripts/        download and analysis entry points
data/raw/       dataset (gitignored)
figures/        generated plots (gitignored)
```
