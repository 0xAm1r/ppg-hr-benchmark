"""Evaluating estimators across subjects, split by activity.

A single pooled MAE hides the whole problem: an estimator can look
respectable overall while failing completely whenever the subject moves.
Everything here reports rest and motion separately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .baseline import align
from .data import ACTIVITY_NAMES, UNKNOWN_ACTIVITY, Subject, load_subject

# Activities involving sustained arm motion, where wrist PPG degrades.
MOVING_CODES = (2, 4, 7)  # stairs, cycling, walking

# An estimator maps a Subject to one HR value per 2 s window.
Estimator = Callable[[Subject], np.ndarray]


@dataclass
class Result:
    """Per-subject scores for one estimator."""

    sid: str
    mae_overall: float
    mae_rest: float
    mae_motion: float
    n_windows: int
    per_activity: dict[str, float] = field(default_factory=dict)


def score(subject: Subject, pred: np.ndarray) -> Result:
    """Score one subject's predictions against its ECG ground truth."""
    pred, truth = align(pred, subject.hr)
    err = np.abs(pred - truth)
    codes = subject.window_activity()[: len(pred)]
    moving = np.isin(codes, MOVING_CODES)
    # Windows with no activity label belong in neither bucket; counting
    # them as rest would dilute the rest score with unknown conditions.
    known = codes != UNKNOWN_ACTIVITY
    resting = known & ~moving

    per_activity = {}
    for code in sorted(set(codes.tolist())):
        m = codes == code
        per_activity[ACTIVITY_NAMES.get(code, str(code))] = float(err[m].mean())

    return Result(
        sid=subject.sid,
        mae_overall=float(err.mean()),
        # nan rather than 0 when a subject has no windows of that kind,
        # so an absent condition never looks like a perfect score.
        mae_rest=float(err[resting].mean()) if resting.any() else float("nan"),
        mae_motion=float(err[moving].mean()) if moving.any() else float("nan"),
        n_windows=len(pred),
        per_activity=per_activity,
    )


def evaluate(
    estimator: Estimator, sids: Iterable[str], verbose: bool = True
) -> list[Result]:
    """Run an estimator over several subjects."""
    results = []
    for sid in sids:
        subject = load_subject(sid)
        results.append(score(subject, estimator(subject)))
        if verbose:
            r = results[-1]
            print(
                f"  {r.sid:>4}  overall {r.mae_overall:6.2f}  "
                f"rest {r.mae_rest:6.2f}  motion {r.mae_motion:6.2f}"
            )
    return results


def summarise(results: list[Result]) -> str:
    """A table of per-subject scores, with the mean across subjects."""
    lines = [
        f"{'subject':>8}  {'windows':>7}  {'overall':>7}  {'rest':>7}  {'motion':>7}",
        "-" * 44,
    ]
    for r in results:
        lines.append(
            f"{r.sid:>8}  {r.n_windows:>7}  {r.mae_overall:>7.2f}  "
            f"{r.mae_rest:>7.2f}  {r.mae_motion:>7.2f}"
        )
    lines.append("-" * 44)
    lines.append(
        f"{'mean':>8}  {'':>7}  "
        f"{np.mean([r.mae_overall for r in results]):>7.2f}  "
        f"{np.nanmean([r.mae_rest for r in results]):>7.2f}  "
        f"{np.nanmean([r.mae_motion for r in results]):>7.2f}"
    )
    return "\n".join(lines)
