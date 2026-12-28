"""Rebuild the comparison charts from a paired benchmark CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
INK = "#162e44"
MUTED = "#495f73"
GRID = "#dbe4ea"
TEAL = "#00796d"
RUST = "#b24a1b"
METHODS = ("baseline", "tracking")
METRICS = ("overall", "rest", "transient", "motion")


def load_pairs(path):
    """Match by subject ID, independent of row order, before averaging."""
    by_method = {m: {} for m in METHODS}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method not in by_method:
                continue
            sid = row["sid"]
            if sid in by_method[method]:
                raise ValueError(f"duplicate {method} score for {sid}")
            by_method[method][sid] = row
    base, tracked = (by_method[m] for m in METHODS)
    if not base or base.keys() != tracked.keys():
        raise ValueError("baseline and tracking must cover the same subjects")
    ids = sorted(base, key=lambda s: int(s.removeprefix("S")))
    for sid in ids:
        if int(base[sid]["n_windows"]) <= 0 or base[sid]["n_windows"] != tracked[sid]["n_windows"]:
            raise ValueError(f"{sid}: window counts must match and be positive")
    scores = np.array([
        [[float(by_method[m][sid]["mae_" + key] or "nan") for key in METRICS]
         for sid in ids] for m in METHODS
    ])
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("comparison requires a nonnegative MAE in every activity group")
    return ids, scores


def header(fig, title, caption):
    fig.text(.045, .915, title, size=19, weight="bold", color=INK)
    fig.text(.045, .85, caption, size=12, color=MUTED)


def comparison(scores):
    means = scores.mean(axis=1)
    fig = plt.figure(figsize=(10.5, 5.2))
    n = scores.shape[1]
    header(fig, "Heart rate error by activity",
           f"PPG-DaLiA   /   {n} subjects   /   Mean absolute error in bpm   /   Lower is better")
    ax = fig.add_axes([.19, .105, .61, .625])
    y = np.arange(len(METRICS))
    limit = max(1, means.max() * 1.22)
    ax.set(xlim=(0, limit), ylim=(len(y) - .55, -.55))
    ax.set_yticks(y, ["Overall", "Rest", "Transitions", "Motion"], size=12, color=INK)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 5, 10]))
    ax.tick_params(length=0, pad=9, labelcolor=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=.8)
    ax.spines[:].set_visible(False)
    for offset, label, values, color in zip(
        (-.16, .16), ("FFT baseline", "Peak tracking"), means, (INK, TEAL)
    ):
        bars = ax.barh(y + offset, values, height=.255, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=5, size=11, color=color, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2, frameon=False,
              borderaxespad=0, handlelength=1.3, labelcolor=INK, fontsize=11)
    ax.text(1.13, 1.045, "Change", transform=ax.transAxes,
            ha="center", color=MUTED, size=11)
    for i, delta in enumerate(means[1] - means[0]):
        ax.text(1.13, i, f"{delta:+.2f}".replace("-", "−"), transform=ax.get_yaxis_transform(),
                color=TEAL if delta <= 0 else RUST, size=13, weight="bold",
                va="center", ha="center")
    return fig


def subjects(ids, scores):
    """Show individual changes on a shared scale, preserving small losses."""
    fig = plt.figure(figsize=(10.5, 6.8))
    changes = scores[1] - scores[0]
    header(fig, "Where does tracking help?",
           "Change in MAE from the FFT baseline (bpm)   /   Negative values mean lower error")
    columns = [METRICS.index(k) for k in ("overall", "motion")]
    selected = changes[:, columns]
    lo = min(0, selected.min())
    hi = max(0, selected.max())
    pad = max(1, .2 * (hi - lo))
    y = np.arange(len(ids))
    for j, label in enumerate(["Overall", "Motion"]):
        ax = fig.add_axes([.092 + .465 * j, .09, .388, .65])
        values = selected[:, j]
        ax.set(xlim=(lo - pad, hi + pad), ylim=(len(y) - .45, -.55))
        ax.set_yticks(y, ids, size=10)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelcolor=MUTED)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.axvline(0, color=MUTED, lw=1.1)
        wins = np.count_nonzero(values < 0)
        ax.set_title(f"{label}   /   {wins} of {len(ids)} improved", loc="left",
                     pad=12, weight="bold", color=INK, size=12)
        for i, value in enumerate(values):
            color = TEAL if value <= 0 else RUST
            ax.plot([0, value], [i, i], lw=2, color=color, solid_capstyle="round")
            ax.plot(value, i, marker="o", ms=6, color=color)
            ax.annotate(f"{value:+.2f}".replace("-", "−"), (value, i),
                        xytext=(-7 if value <= 0 else 7, 0), textcoords="offset points",
                        ha="right" if value <= 0 else "left", va="center", size=9, color=color)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ROOT / "docs" / "benchmark.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    ids, scores = load_pairs(args.csv)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, fig in [("comparison", comparison(scores)), ("subjects", subjects(ids, scores))]:
        path = args.out / f"{name}.png"
        fig.savefig(path, dpi=180, facecolor="white")
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
