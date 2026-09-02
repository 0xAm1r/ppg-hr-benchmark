"""Download and unpack PPG-DaLiA from the UCI ML repository.

The archive is ~1.6 GB. It unpacks to data/raw/PPG_FieldStudy/S1..S15,
one pickle per subject.
"""

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _progress(done: int, block: int, total: int) -> None:
    if total <= 0:
        return
    pct = min(100.0, done * block * 100.0 / total)
    mb = done * block / 1e6
    sys.stdout.write(f"\r  {pct:5.1f}%  {mb:7.1f} MB")
    sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "ppg_dalia.zip"

    if zip_path.exists() and not args.force:
        print(f"archive already present: {zip_path}")
    else:
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zip_path, _progress)
        print()

    print("unpacking")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(RAW)

    # The outer zip contains a nested PPG_FieldStudy.zip in some mirrors.
    for nested in RAW.rglob("PPG_FieldStudy.zip"):
        print(f"unpacking nested {nested.name}")
        with zipfile.ZipFile(nested) as z:
            z.extractall(nested.parent)

    subjects = sorted(RAW.rglob("S*/S*.pkl"))
    print(f"found {len(subjects)} subject files")
    for s in subjects:
        print(f"  {s.relative_to(RAW)}")


if __name__ == "__main__":
    main()
