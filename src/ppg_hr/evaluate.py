"""Evaluating estimators across subjects, split by activity.

A single pooled MAE hides the whole problem: an estimator can look
respectable overall while failing completely whenever the subject moves.
Everything here reports rest and motion separately.

"Rest" is shorthand for the remaining labelled activities, including
table soccer. Transitions and missing labels are excluded from this group.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from .baseline import align
from .data import ACTIVITY_NAMES, UNKNOWN_ACTIVITY, Subject, load_subject

# Activities involving sustained arm motion, where wrist PPG degrades.
MOVING_CODES = (2, 4, 7)  # stairs, cycling, walking

# The gaps between labelled activities. Reported on its own: these
# windows are unstructured movement, so they belong in neither bucket.
TRANSIENT_CODE = 0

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
    mae_transient: float = float("nan")
    # Lowest MAE reachable by picking the best spectral peak available
    # in each window: the ceiling for any peak-selection method.
    mae_oracle: float = float("nan")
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
    transient = codes == TRANSIENT_CODE
    resting = known & ~moving & ~transient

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
        mae_transient=(
            float(err[transient].mean()) if transient.any() else float("nan")
        ),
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
                f"rest {r.mae_rest:6.2f}  transient {r.mae_transient:6.2f}  "
                f"motion {r.mae_motion:6.2f}"
            )
    return results


def _mean(values):
    """Missing conditions stay undefined even if absent for every subject."""
    observed = [value for value in values if np.isfinite(value)]
    return np.mean(observed) if observed else float("nan")


def summarise(results: list[Result]) -> str:
    """A table of per-subject scores, with the mean across subjects."""
    show_oracle = any(np.isfinite(r.mae_oracle) for r in results)
    head = (
        f"{'subject':>8}  {'windows':>7}  {'overall':>7}  {'rest':>7}  "
        f"{'transnt':>7}  {'motion':>7}"
    )
    if show_oracle:
        head += f"  {'oracle':>7}"
    lines = [head, "-" * len(head)]
    for r in results:
        row = (
            f"{r.sid:>8}  {r.n_windows:>7}  {r.mae_overall:>7.2f}  "
            f"{r.mae_rest:>7.2f}  {r.mae_transient:>7.2f}  {r.mae_motion:>7.2f}"
        )
        if show_oracle:
            row += f"  {r.mae_oracle:>7.2f}"
        lines.append(row)
    lines.append("-" * len(head))
    mean = (
        f"{'mean':>8}  {'':>7}  "
        f"{np.mean([r.mae_overall for r in results]):>7.2f}  "
        f"{_mean([r.mae_rest for r in results]):>7.2f}  "
        f"{_mean([r.mae_transient for r in results]):>7.2f}  "
        f"{_mean([r.mae_motion for r in results]):>7.2f}"
    )
    if show_oracle:
        mean += f"  {_mean([r.mae_oracle for r in results]):>7.2f}"
    lines.append(mean)
    return "\n".join(lines)
