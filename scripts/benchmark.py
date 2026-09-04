"""Run every estimator over every available subject."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import accel, baseline, evaluate, tracking
from ppg_hr.data import available_subjects

RESULTS = Path(__file__).resolve().parents[1] / "results"

METHODS = {
    "baseline": lambda s: baseline.estimate_hr(s.ppg),
    "accel": accel.estimate_hr,
    "tracking": tracking.estimate_hr,
    # Tracking with the accelerometer prior switched on. Kept as a
    # separate method because it measures worse -- see tracking.py.
    "tracking-acc": lambda s: tracking.estimate_hr(s, use_acc=True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids, e.g. S1 S2 (default: all available)")
    ap.add_argument("--method", default="baseline", choices=sorted(METHODS))
    ap.add_argument("--oracle", action="store_true",
                    help="also report the best-available-peak ceiling")
    args = ap.parse_args()

    sids = args.subjects or available_subjects()
    if not sids:
        raise SystemExit("no subjects found — run scripts/download_dalia.py")

    print(f"method: {args.method}   subjects: {len(sids)}")
    results = evaluate.evaluate(METHODS[args.method], sids)

    if args.oracle:
        from ppg_hr.data import load_subject
        for r in results:
            subj = load_subject(r.sid)
            pred, truth = baseline.align(tracking.oracle_hr(subj), subj.hr)
            r.mae_oracle = float(np.mean(np.abs(pred - truth)))
    print()
    print(evaluate.summarise(results))

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.method}.json"
    out.write_text(json.dumps([r.__dict__ for r in results], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
