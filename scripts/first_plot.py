"""The problem statement, as one figure.

Ground-truth HR from chest ECG against the naive PPG-only estimate,
with activity segments shaded. The baseline tracks at rest and diverges
during motion.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import baseline
from ppg_hr.data import ACTIVITY_NAMES, load_subject

FIGURES = Path(__file__).resolve().parents[1] / "figures"

# Motion-heavy activities, where the baseline is expected to fail.
MOVING = {2, 4, 7}  # stairs, cycling, walking


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S1")
    args = ap.parse_args()

    subj = load_subject(args.subject)
    pred = baseline.estimate_hr(subj.ppg)
    pred, truth = baseline.align(pred, subj.hr)
    t = subj.window_times()[: len(pred)] / 60.0  # minutes
    codes = subj.window_activity()[: len(pred)]

    err = np.abs(pred - truth)
    moving = np.isin(codes, list(MOVING))

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )

    # Shade contiguous runs of motion.
    edges = np.diff(moving.astype(int), prepend=0, append=0)
    for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color="crimson", alpha=0.10, lw=0)
        ax2.axvspan(t[a], t[min(b, len(t) - 1)], color="crimson", alpha=0.10, lw=0)

    ax.plot(t, truth, color="#222", lw=1.8, label="ECG ground truth")
    ax.plot(t, pred, color="#d62728", lw=1.0, alpha=0.85,
            label="PPG baseline (bandpass + FFT peak)")
    ax.set_ylabel("heart rate (bpm)")
    ax.set_title(
        f"{subj.sid}: wrist-PPG heart rate vs ECG ground truth "
        f"(shaded = walking / stairs / cycling)"
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    ax2.plot(t, err, color="#d62728", lw=0.9)
    ax2.set_ylabel("|error| (bpm)")
    ax2.set_xlabel("time (minutes)")
    ax2.grid(alpha=0.25)

    FIGURES.mkdir(exist_ok=True)
    out = FIGURES / f"{subj.sid}_baseline_vs_truth.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)

    rest = ~moving
    print(f"subject         {subj.sid}")
    print(f"duration        {subj.duration_s / 60:.1f} min")
    print(f"windows         {len(pred)}")
    print(f"MAE overall     {baseline.mae(pred, truth):6.2f} bpm")
    if rest.any():
        print(f"MAE at rest     {np.mean(err[rest]):6.2f} bpm")
    if moving.any():
        print(f"MAE in motion   {np.mean(err[moving]):6.2f} bpm")
    print()
    print("per activity:")
    for code in sorted(set(codes)):
        m = codes == code
        print(f"  {ACTIVITY_NAMES.get(code, code):<14} "
              f"{np.mean(err[m]):6.2f} bpm  ({m.sum()} windows)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
