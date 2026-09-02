"""Download and unpack PPG-DaLiA from the UCI ML repository.

The archive is ~1.6 GB and the UCI mirror is slow — measured around
80 KB/s, so budget several hours. The server does not honour Range
requests (it answers 200, not 206), so an interrupted transfer cannot
be resumed and every retry restarts from zero. The transfer is
therefore guarded by a generous throughput floor: abort only when the
connection is genuinely dead, never merely slow.

Unpacks to data/raw/PPG_FieldStudy/S1..S15, one pickle per subject.
"""

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# The mirror pauses for minutes mid-transfer, and nothing can be
# resumed, so a premature abort throws away the entire download —
# observed at 1231 MB after 45 minutes. Wait out pauses up to 20
# minutes; only a genuinely dead connection should end an attempt.
SPEED_LIMIT = 100
SPEED_TIME = 1200
MAX_ATTEMPTS = 6


def fetch(url: str, dest: Path) -> None:
    """Stream url to dest via curl, retrying on stall.

    The UCI host ignores Range requests, so a partial file cannot be
    resumed; each attempt restarts into a temp file.
    """
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"  attempt {attempt}/{MAX_ATTEMPTS}")
        started = time.monotonic()
        proc = subprocess.run(
            [
                "curl", "-L", "--fail", "--progress-bar",
                "--speed-limit", str(SPEED_LIMIT),
                "--speed-time", str(SPEED_TIME),
                "-o", str(tmp), url,
            ]
        )
        mins = (time.monotonic() - started) / 60
        got = tmp.stat().st_size if tmp.exists() else 0

        if proc.returncode == 0 and got > 0:
            tmp.replace(dest)
            print(f"  got {got / 1e6:.0f} MB in {mins:.1f} min")
            return

        print(f"  failed (curl {proc.returncode}) after {got / 1e6:.0f} MB, {mins:.1f} min")
        tmp.unlink(missing_ok=True)
        if attempt == MAX_ATTEMPTS:
            raise SystemExit("download failed; try again later")
        time.sleep(10 * attempt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "ppg_dalia.zip"

    if zip_path.exists() and not args.force:
        print(f"archive already present: {zip_path}")
    else:
        free = shutil.disk_usage(RAW).free / 1e9
        if free < 6:
            raise SystemExit(f"only {free:.1f} GB free; need ~6 GB for zip + unpacked")
        print(f"downloading {URL}\n  ~1.6 GB at ~80 KB/s — this takes hours, and cannot be resumed")
        fetch(URL, zip_path)

    print("verifying archive")
    with zipfile.ZipFile(zip_path) as z:
        if (bad := z.testzip()) is not None:
            raise SystemExit(f"archive corrupt at {bad}; re-run with --force")
        print("unpacking")
        z.extractall(RAW)

    # Some mirrors nest a second zip inside the outer one.
    for nested in RAW.rglob("PPG_FieldStudy.zip"):
        print(f"unpacking nested {nested.name}")
        with zipfile.ZipFile(nested) as z:
            z.extractall(nested.parent)

    subjects = sorted(RAW.rglob("S*/S*.pkl"))
    print(f"found {len(subjects)} subject files")
    if not subjects:
        raise SystemExit("no subject pickles found — archive layout unexpected")


if __name__ == "__main__":
    main()
