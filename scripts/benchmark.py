"""Score one or all offline methods on PPG-DaLiA."""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import accel, baseline, evaluate, tracking
from ppg_hr.data import available_subjects, load_subject

RESULTS = Path(__file__).resolve().parents[1] / "results"

METHODS = {
    "baseline": lambda s: baseline.estimate_hr(s.ppg),
    "accel": accel.estimate_hr,
    "tracking": tracking.estimate_hr,
    "tracking-acc": tracking.estimate_hr_with_acc,
}


def record(result):
    """Use JSON null and empty CSV cells for unavailable scores."""
    row = asdict(result)
    for key, value in row.items():
        if isinstance(value, float) and math.isnan(value):
            row[key] = None
    return row


def run(sids, methods, oracle=False):
    """Load each recording once and compare methods over identical windows."""
    scores = {name: [] for name in methods}
    for sid in sids:
        print(f"Scoring {sid}", flush=True)
        subject = load_subject(sid)
        estimates = {name: METHODS[name](subject) for name in methods}
        n = min(len(subject.hr), *(len(p) for p in estimates.values()))
        if not n:
            raise ValueError(f"{sid}: no common windows to score")
        if oracle:
            best = baseline.mae(tracking.oracle_hr(subject)[:n], subject.hr[:n])
        for name, pred in estimates.items():
            result = evaluate.score(subject, pred[:n])
            if oracle:
                result.mae_oracle = best
            scores[name].append(result)
    return scores


def write_results(scores, directory):
    directory.mkdir(exist_ok=True, parents=True)
    for name, results in scores.items():
        out = directory / f"{name}.json"
        rows = [record(r) for r in results]
        out.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
        print(f"\n{name}\n{evaluate.summarise(results)}\nwrote {out}")

    if len(scores) > 1:
        path = directory / "benchmark.csv"
        with path.open("w", newline="") as stream:
            fields = ["method", "sid", "n_windows", "mae_overall", "mae_rest",
                      "mae_transient", "mae_motion", "mae_oracle"]
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for name, results in scores.items():
                for result in results:
                    row = record(result)
                    del row["per_activity"]
                    writer.writerow({"method": name, **row})
        print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", nargs="+", help="e.g. S1 S2 (default: all available)")
    ap.add_argument("--method", default="baseline", choices=[*METHODS, "all"])
    ap.add_argument("--oracle", action="store_true",
                    help="also report the ECG-guided peak selection reference")
    args = ap.parse_args()
    sids = args.subjects or available_subjects()
    if not sids:
        ap.error("no subjects found — run scripts/download_dalia.py")
    if len(sids) != len(set(sids)):
        ap.error("duplicate subject IDs would bias the average")
    methods = list(METHODS) if args.method == "all" else [args.method]
    write_results(run(sids, methods, args.oracle), RESULTS)


if __name__ == "__main__":
    main()
