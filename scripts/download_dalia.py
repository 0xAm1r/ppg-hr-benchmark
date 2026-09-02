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

# The mirror drops the connection at random points deep into the
# transfer (curl 18 and 56, observed at 122, 222, 488, 701 and 1231 MB)
# and does not honour Range requests, so every drop costs the whole
# file. curl's own --retry makes this worse, not better: it reconnects
# from byte zero, silently discarding whatever had arrived.
#
# If this script keeps failing, fetch the archive with a browser --
# which handles these drops far better -- and point the tools at it:
#     PPG_HR_DATA=/path/to/extracted python scripts/benchmark.py
# or drop the zip at data/raw/ppg_dalia.zip and re-run this script,
# which will verify and unpack it without re-downloading.
SPEED_LIMIT = 100
SPEED_TIME = 1200

# UCI is markedly more willing to serve a browser-shaped request.
BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
REFERER = "https://archive.ics.uci.edu/dataset/495/ppg+dalia"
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
                "-H", f"User-Agent: {BROWSER_UA}",
                "-H", f"Referer: {REFERER}",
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

    # A browser saves the file under the name in the URL, so accept that
    # spelling too rather than downloading 2.9 GB a second time.
    existing = next(
        (p for p in (zip_path, RAW / "ppg+dalia.zip") if p.exists()), None
    )

    if existing is not None and not args.force:
        zip_path = existing
        print(f"archive already present: {zip_path}")
    else:
        free = shutil.disk_usage(RAW).free / 1e9
        if free < 9:
            raise SystemExit(f"only {free:.1f} GB free; need ~9 GB for zip + unpacked")
        print(f"downloading {URL}\n  ~2.9 GB, cannot be resumed — a browser is more reliable")
        fetch(URL, zip_path)

    print("verifying archive")
    with zipfile.ZipFile(zip_path) as z:
        if (bad := z.testzip()) is not None:
            raise SystemExit(f"archive corrupt at {bad}; re-run with --force")
        print("unpacking")
        z.extractall(RAW)

    # The outer archive holds a second zip (data.zip on the current
    # mirror, PPG_FieldStudy.zip on others), so unpack whatever turns up
    # rather than matching one hardcoded name.
    for nested in sorted(RAW.rglob("*.zip")):
        if nested == zip_path:
            continue
        print(f"unpacking nested {nested.name}")
        with zipfile.ZipFile(nested) as z:
            z.extractall(nested.parent)

    subjects = sorted(RAW.rglob("S*/S*.pkl"))
    print(f"found {len(subjects)} subject files")
    if not subjects:
        raise SystemExit("no subject pickles found — archive layout unexpected")


if __name__ == "__main__":
    main()
