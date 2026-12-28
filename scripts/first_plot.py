"""Inspect a recording against its ECG labels and print benchmark scores."""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import accel, baseline, evaluate, tracking
from ppg_hr.data import STEP_S, load_subject

FIGURES = Path(__file__).resolve().parents[1] / "figures"


def smooth(errors, seconds=60):
    """Average available samples only, including at the recording boundaries."""
    kernel = np.ones(min(len(errors), int(seconds / STEP_S)))
    count = np.convolve(np.ones_like(errors), kernel, mode="same")
    return np.convolve(errors, kernel, mode="same") / count


def walking_example(subject, n_seconds=120):
    """Show the start of the first long walking bout, with full track history."""
    codes = subject.window_activity()
    changes = np.diff((codes == 7).astype(int), prepend=0, append=0)
    count = int(n_seconds / STEP_S)
    bouts = zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
    start = next((a for a, b in bouts if b - a >= count), None)
    if start is None:
        raise ValueError(f"{subject.sid}: no {n_seconds} s walking bout")
    section = slice(start, start + count)
    times = np.arange(count) * STEP_S
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    fig.subplots_adjust(left=.095, right=.955, top=.69, bottom=.185)
    fig.text(.046, .88, f"{subject.sid}   /   First {n_seconds} seconds of a walking bout",
             fontsize=18, color="#162e44", weight="bold")
    for signal, label, color, marker in [
        (baseline.estimate_hr(subject.ppg), "FFT baseline", "#b24a1b", "o"),
        (tracking.estimate_hr(subject), "Peak tracking", "#00796d", "s"),
        (subject.hr, "ECG reference", "#162e44", None),
    ]:
        ax.plot(times, signal[section], color=color, label=label, marker=marker,
                ms=4, lw=1.6 if marker else 2.7)
    ax.set_xticks(np.arange(0, n_seconds + 1, 20))
    ax.set_xlabel("Seconds from walking onset", color="#495f73", labelpad=9, size=11)
    ax.set_ylabel("Heart rate (bpm)", color="#495f73", labelpad=9, size=11)
    ax.grid(axis="y", color="#dbe4ea", lw=.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelcolor="#495f73")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=3, frameon=False,
              borderaxespad=0, labelcolor="#162e44", fontsize=11)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject", default="S1")
    ap.add_argument("--compare", action="store_true", help="add accelerometer notching")
    ap.add_argument("--tracking", action="store_true", help="add peak tracking")
    ap.add_argument("--walking", action="store_true",
                    help="plot the first two minutes of a walking bout instead")
    args = ap.parse_args()

    subj = load_subject(args.subject)
    if args.walking:
        if args.compare or args.tracking:
            ap.error("--walking includes tracking and baseline only. Run it separately.")
        fig = walking_example(subj)
        FIGURES.mkdir(exist_ok=True)
        out = FIGURES / f"{subj.sid}_walking.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print(f"wrote {out}")
        return

    estimates = [("FFT baseline", baseline.estimate_hr(subj.ppg), "#a64b18")]
    if args.compare:
        estimates.append(("ACC notching", accel.estimate_hr(subj), "#5851ae"))
    if args.tracking:
        estimates.append(("Tracking", tracking.estimate_hr(subj), "#00756b"))

    t = subj.window_times() / 60.0
    moving = np.isin(subj.window_activity(), evaluate.MOVING_CODES)
    fig, (rates, errors) = plt.subplots(
        2, 1, figsize=(13, 7), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    edges = np.diff(moving.astype(int), prepend=0, append=0)
    half_step = STEP_S / 120
    for ax in (rates, errors):
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            ax.axvspan(t[a] - half_step, t[b - 1] + half_step, color="#eae6d9", lw=0)
        ax.grid(axis="y", alpha=0.25)
        ax.margins(x=0)
        ax.spines[["right", "top"]].set_visible(False)

    print(f"{subj.sid}   {subj.duration_s / 60:.1f} min")
    for name, estimate, color in estimates:
        pred, truth = baseline.align(estimate, subj.hr)
        result = evaluate.score(subj, pred)
        print(f"\n{name} (MAE in bpm, {result.n_windows} windows)")
        for key in ("overall", "rest", "transient", "motion"):
            value = getattr(result, "mae_" + key)
            if np.isfinite(value):
                print(f"  {key:<14} {value:6.2f}")
        print("  per activity")
        for activity, value in result.per_activity.items():
            print(f"    {activity:<14} {value:6.2f}")
        times = t[:len(pred)]
        rates.plot(times, pred, color=color, lw=0.7, alpha=0.55, label=name)
        errors.plot(times, smooth(np.abs(pred - truth)), color=color, lw=1.3, label=name)

    rates.plot(t, subj.hr, color="#14293b", lw=1.8, label="ECG reference")
    rates.set_ylabel("Heart rate (bpm)")
    rates.set_title(f"{subj.sid}  /  Shading marks walking, stairs and cycling", loc="left")
    errors.set_ylabel("1 min mean absolute\nerror (bpm)")
    errors.set_xlabel("Time (minutes)")
    rates.legend(loc="upper left", ncol=len(estimates) + 1)
    errors.legend(loc="upper left", ncol=len(estimates))

    FIGURES.mkdir(exist_ok=True)
    suffix = ("_compare" if args.compare else "") + ("_tracking" if args.tracking else "")
    out = FIGURES / f"{subj.sid}_baseline_vs_truth{suffix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
