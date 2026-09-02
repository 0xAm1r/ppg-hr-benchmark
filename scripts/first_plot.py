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

from ppg_hr import accel, baseline
from ppg_hr.data import ACTIVITY_NAMES, UNKNOWN_ACTIVITY, load_subject

FIGURES = Path(__file__).resolve().parents[1] / "figures"

# Motion-heavy activities, where the baseline is expected to fail.
MOVING = {2, 4, 7}  # stairs, cycling, walking


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="S1")
    ap.add_argument("--compare", action="store_true",
                    help="overlay the accelerometer-informed estimate too")
    args = ap.parse_args()

    subj = load_subject(args.subject)
    pred = baseline.estimate_hr(subj.ppg)
    pred, truth = baseline.align(pred, subj.hr)
    accel_pred = None
    if args.compare:
        accel_pred, _ = baseline.align(accel.estimate_hr(subj), subj.hr)
        accel_pred = accel_pred[: len(pred)]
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

    # Estimates are drawn thin and translucent: per-window jitter is the
    # honest picture, but at 4600 windows it buries the ground truth if
    # given equal weight.
    ax.plot(t, pred, color="#d62728", lw=0.6, alpha=0.5,
            label="PPG baseline (bandpass + FFT peak)")
    if accel_pred is not None:
        ax.plot(t, accel_pred, color="#1f77b4", lw=0.6, alpha=0.5,
                label="accelerometer-informed")
    ax.plot(t, truth, color="#111", lw=2.0, label="ECG ground truth", zorder=5)
    ax.set_ylabel("heart rate (bpm)")
    ax.set_title(
        f"{subj.sid}: wrist-PPG heart rate vs ECG ground truth "
        f"(shaded = walking / stairs / cycling)"
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)

    # A 30-window (1 minute) rolling mean: per-window error is too noisy
    # to compare methods by eye, and the trend is what matters here.
    def smooth(x, w=30):
        return np.convolve(x, np.ones(w) / w, mode="same")

    ax2.plot(t, smooth(err), color="#d62728", lw=1.2, label="baseline")
    if accel_pred is not None:
        ax2.plot(t, smooth(np.abs(accel_pred - truth)), color="#1f77b4",
                 lw=1.2, label="accel-informed")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.set_ylabel("|error|, 1 min mean\n(bpm)")
    ax2.set_xlabel("time (minutes)")
    ax2.grid(alpha=0.25)

    FIGURES.mkdir(exist_ok=True)
    suffix = "_compare" if accel_pred is not None else ""
    out = FIGURES / f"{subj.sid}_baseline_vs_truth{suffix}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)

    # Windows the activity channel does not cover belong in neither bucket.
    known = codes != UNKNOWN_ACTIVITY
    rest = known & ~moving
    print(f"subject         {subj.sid}")
    print(f"duration        {subj.duration_s / 60:.1f} min")
    print(f"windows         {len(pred)}")
    print(f"MAE overall     {baseline.mae(pred, truth):6.2f} bpm")
    if rest.any():
        print(f"MAE at rest     {np.mean(err[rest]):6.2f} bpm")
    if moving.any():
        print(f"MAE in motion   {np.mean(err[moving]):6.2f} bpm")
    if accel_pred is not None:
        aerr = np.abs(accel_pred - truth)
        print()
        print("accelerometer-informed:")
        print(f"  MAE overall   {aerr.mean():6.2f} bpm")
        if rest.any():
            print(f"  MAE at rest   {aerr[rest].mean():6.2f} bpm")
        if moving.any():
            print(f"  MAE in motion {aerr[moving].mean():6.2f} bpm")
    print()
    print("per activity:")
    for code in sorted(set(codes)):
        m = codes == code
        print(f"  {ACTIVITY_NAMES.get(code, code):<14} "
              f"{np.mean(err[m]):6.2f} bpm  ({m.sum()} windows)")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
