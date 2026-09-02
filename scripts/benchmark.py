"""Run every estimator over every available subject."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import accel, baseline, evaluate
from ppg_hr.data import available_subjects

RESULTS = Path(__file__).resolve().parents[1] / "results"

METHODS = {
    "baseline": lambda s: baseline.estimate_hr(s.ppg),
    "accel": accel.estimate_hr,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None,
                    help="subject ids, e.g. S1 S2 (default: all available)")
    ap.add_argument("--method", default="baseline", choices=sorted(METHODS))
    args = ap.parse_args()

    sids = args.subjects or available_subjects()
    if not sids:
        raise SystemExit("no subjects found — run scripts/download_dalia.py")

    print(f"method: {args.method}   subjects: {len(sids)}")
    results = evaluate.evaluate(METHODS[args.method], sids)
    print()
    print(evaluate.summarise(results))

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.method}.json"
    out.write_text(json.dumps([r.__dict__ for r in results], indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
