# Wrist heart rate during motion

Can a wrist sensor tell a heartbeat from a footstep? During walking, the
strongest peak in a photoplethysmography (PPG) signal can follow arm swing.
This benchmark compares four ways to pick a pulse rate and checks each
estimate against chest ECG labels from [PPG-DaLiA](https://doi.org/10.24432/C53890).

**Tracking spectral peaks across windows reduced mean absolute error in
motion from 30.55 to 27.55 bpm.** It helped 13 of 15 participants in motion.
The remaining error is substantial, and the same method did worse for
some participants.

![Mean absolute error for the FFT baseline and peak tracking across 15 participants. The largest reduction is 3.00 bpm in motion.](docs/comparison.png)

## Results

Each cell is the mean of participants' mean absolute errors (MAE), in beats
per minute. Each participant has equal weight. Lower is better.

| Method | Overall | Rest | Transitions | Motion |
| :--- | ---: | ---: | ---: | ---: |
| [FFT baseline](src/ppg_hr/baseline.py) | 17.81 | 11.74 | 21.76 | 30.55 |
| [Accelerometer notching](src/ppg_hr/accel.py) | 17.86 | 11.92 | 21.56 | 30.46 |
| [Tracking with accelerometer penalty](src/ppg_hr/tracking.py) | 17.90 | 12.44 | 22.11 | 28.49 |
| [Peak tracking](src/ppg_hr/tracking.py) | **16.43** | **11.08** | **20.31** | **27.55** |

**Does the accelerometer help?** Removing frequencies near strong motion
peaks reduced error by 0.09 bpm in motion but increased it by 0.05 bpm
overall. Downweighting those peaks within the tracker increased overall
error by 1.47 bpm compared with tracking alone. Neither approach improved
on the PPG-only tracker here.

**How much does peak selection matter?** As a diagnostic, an oracle uses
the ECG answer to pick the nearest candidate peak in each window. Its
overall MAE was **3.28 bpm**. That gives a reference for this candidate
set. The oracle cannot estimate heart rate from wrist signals alone.

<details>
<summary>See the change for each participant</summary>

![Paired differences in MAE. Tracking improved 10 of 15 participants overall and 13 of 15 in motion.](docs/subjects.png)

[Download the scores for all four methods](docs/benchmark.csv).
Changes are calculated before rounding. Negative values mean tracking
reduced error.

</details>

## Two minutes of walking

![First two minutes of S1 walking. The FFT baseline jumps to nearly 160 bpm twice while the ECG stays near 80 bpm. Tracking avoids those spikes but also drifts.](docs/S1_walking.png)

The baseline jumps to nearly 160 bpm twice. Tracking avoids those spikes,
but it still drifts above 100 bpm while the ECG reference stays near 80.
The plot uses the first continuous two-minute walking segment for S1.
Both methods process the full recording before the plot is cropped.

## Reproduce the comparison charts

Run these commands from the repository root with Python 3.12 or 3.13.
The tests use synthetic signals. The charts use the included scores, so
neither step needs the raw recordings.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/plot_results.py
```

Open `figures/comparison.png` and `figures/subjects.png`. To regenerate
the README images in place, run `python scripts/plot_results.py --out docs`.

## Run the benchmark from the recordings

1. Download the [UCI archive](https://archive.ics.uci.edu/dataset/495/ppg+dalia)
   with the script below. Allow **9 GB free** for compact mode, including
   the 2.7 GiB download and temporary files. It checks the archive's SHA-256
   digest, processes one recording at a time and saves only the two wrist
   signals, ECG-derived heart rate and activity. Only load trusted files
   because the dataset uses Python pickle.
2. Run all four methods and the oracle. The benchmark uses every available
   participant. Check that S1 through S15 are present for a full comparison.
3. Generate charts from the new scores.

```bash
python scripts/download_dalia.py --compact
export PPG_HR_DATA=data/processed
python scripts/benchmark.py --method all --oracle
python scripts/plot_results.py results/benchmark.csv
```

The benchmark writes per-method JSON files with activity breakdowns and a
combined CSV to `results/`. These outputs stay local. The CSV contains a
row per participant and method, with the shared window count and MAEs.
The oracle column repeats the same reference for each method.

Omit `--compact` for the complete dataset in `data/raw/` (allow 31 GB
free), and skip the `export` line in a fresh shell. If the download stalls,
save the official ZIP as `data/raw/ppg_dalia.zip`
and run the download script again. If you already extracted the archive,
skip the download and set `export PPG_HR_DATA=/path/to/extracted` before
running the benchmark.

To inspect just one recording, run

```bash
python scripts/benchmark.py --subjects S1 --method tracking --oracle
python scripts/first_plot.py --subject S1 --tracking --compare
python scripts/first_plot.py --subject S1 --walking
```

The second command overlays the baseline, notching and tracking estimates
on the ECG labels. Shading marks motion. The lower panel shows absolute
error averaged over one minute. The third command reproduces the walking
example in `figures/S1_walking.png`.

## How it works

![Signal processing diagram. Wrist PPG supplies spectral peaks. Two methods also use acceleration. ECG labels and activity codes enter at evaluation.](docs/pipeline.svg)

The offline estimators filter the wrist signal at 0.5–4 Hz and compute a
Hann-windowed fast Fourier transform (FFT) over **8 seconds every 2 seconds**.
The baseline takes the strongest frequency in each window. Tracking keeps
up to three competing rate estimates. Peaks near a previous estimate earn
more weight, so a brief burst of motion is less likely to displace the pulse.

The benchmark scores the common prefix of predictions and ECG labels for
each recording. The most frequent valid activity code in a window determines
its group.

| Group | Activities |
| :--- | :--- |
| Motion | Stairs, cycling, walking |
| Rest | Sitting, table soccer, driving, lunch, working |
| Transitions | Intervals between activities (code 0) |
| Unknown | No valid activity label. Included only in overall MAE. |

“Rest” is the benchmark's shorthand for the remaining labelled activities.
It includes some movement. A missing group has no score and contributes
nothing to that group's mean.

## Limitations and next steps

- **Parameter tuning.** Several settings were chosen using recordings from
  this cohort, including S1, S5, S6, S7, S9 and S11. These are descriptive
  results on 15 participants. A held-out evaluation would test generalization.
- **Sustained motion.** A strong cadence peak can eventually take over a
  correct track. A [synthetic regression test](tests/test_baseline.py)
  captures this failure. The next experiment is to separate track persistence
  from peak amplitude when updating confidence.
- **Device constraints.** The offline filter uses future samples. The
  [streaming reference](src/ppg_hr/streaming.py) implements a bounded-history
  FFT baseline with different preprocessing. It is separate from the four
  methods above. A streaming tracker and measurements on the nRF52840 are
  future work.

## Data and license

Code and documentation are available under the [MIT License](LICENSE).
The raw recordings are excluded from this repository.

Reiss, A., Indlekofer, I., & Schmidt, P. (2019).
[PPG-DaLiA](https://doi.org/10.24432/C53890). UCI Machine Learning Repository.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The scores and figures summarize analyses of those recordings.

The accelerometer experiment takes inspiration from Zhang, Pi & Liu,
*TROIKA: A General Framework for Heart Rate Monitoring Using Wrist-Type
Photoplethysmographic Signals During Intensive Physical Exercise* (2015).
It tests a simplified frequency notch without sparse reconstruction.
