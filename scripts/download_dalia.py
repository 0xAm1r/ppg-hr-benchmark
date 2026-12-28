"""Download and unpack PPG-DaLiA from the UCI ML repository.

Use --compact to store only the four benchmark channels in data/processed.
The full extraction in data/raw includes additional signals and raw files.
"""

import argparse
import hashlib
import pickle
import shutil
import subprocess
import tempfile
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


# Fingerprint of the UCI archive used for the published scores. A changed
# archive must be reviewed before its Python pickles are deserialized.
ARCHIVE_SHA256 = "5772387956e34e2e2dc4c2ddbeb98cb70569d5112fa4c13ee98a17680b84a1f3"


def compact(zip_path: Path, dest: Path) -> None:
    """Keep only wrist signals, ECG labels and activity in a separate data tree."""
    with zip_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise SystemExit("unexpected archive checksum; verify the UCI download")
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as outer, tempfile.TemporaryFile(dir=dest) as inner:
        with outer.open("data.zip") as source:
            shutil.copyfileobj(source, inner, length=1024 * 1024)
        with zipfile.ZipFile(inner) as archive:
            for i in range(1, 16):
                sid = f"S{i}"
                print(f"Preparing {sid}", flush=True)
                name = f"PPG_FieldStudy/{sid}/{sid}.pkl"
                with archive.open(name) as source, tempfile.TemporaryFile(dir=dest) as tmp:
                    shutil.copyfileobj(source, tmp, length=1024 * 1024)
                    tmp.seek(0)
                    save_channels(tmp, dest / sid / f"{sid}.pkl")


def save_channels(source, path: Path) -> None:
    """Preserve the fields read by load_subject without changing their values."""
    raw = pickle.load(source, encoding="latin1")
    wrist = raw["signal"]["wrist"]
    subset = {
        "signal": {"wrist": {"BVP": wrist["BVP"], "ACC": wrist["ACC"]}},
        "label": raw["label"],
        "activity": raw["activity"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.part")
    with tmp.open("wb") as stream:
        pickle.dump(subset, stream, protocol=5)
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--compact", action="store_true",
                    help="extract only benchmark channels to data/processed")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "ppg_dalia.zip"

    # A browser saves the file under the name in the URL, so accept that
    # spelling too rather than downloading 2.7 GB a second time.
    existing = next(
        (p for p in (zip_path, RAW / "ppg+dalia.zip") if p.exists()), None
    )

    reuse = existing is not None and not args.force
    # The outer ZIP contains another 2.86 GB ZIP. Its contents expand
    # to 24.13 GB. Compact mode expands one subject at a time (<=1.67 GB).
    required = (6 if args.compact else 28) + (0 if reuse else 3)
    free = shutil.disk_usage(RAW).free / 1e9
    if free < required:
        hint = " Try --compact." if not args.compact else ""
        raise SystemExit(f"only {free:.1f} GB free; allow {required} GB.{hint}")

    if reuse:
        zip_path = existing
        print(f"archive already present: {zip_path}")
    else:
        print(f"downloading {URL}\n  ~2.7 GB, cannot be resumed — a browser is more reliable")
        fetch(URL, zip_path)

    if args.compact:
        compact(zip_path, RAW.parent / "processed")
        print("Ready. From the repo root, set: export PPG_HR_DATA=data/processed")
        return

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
