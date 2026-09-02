"""Loading PPG-DaLiA.

Each subject is one pickle holding an Empatica E4 wrist recording, a
RespiBAN chest recording, and per-window heart-rate labels derived from
the chest ECG.

Sampling rates are fixed by the recording hardware:
    wrist PPG    64 Hz
    wrist ACC    32 Hz
    chest ECG   700 Hz

Labels are one HR value per 2 s, each summarising the preceding 8 s
window. That 8 s / 2 s convention is the benchmark standard for this
dataset, so estimators are expected to produce one value per 2 s too.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FS_PPG = 64.0
FS_ACC = 32.0
FS_ECG = 700.0

WINDOW_S = 8.0
STEP_S = 2.0

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

# Windows the activity channel does not cover.
UNKNOWN_ACTIVITY = -1

# Numeric activity codes used in the dataset's activity channel.
ACTIVITY_NAMES = {
    UNKNOWN_ACTIVITY: "unknown",
    0: "transient",
    1: "sitting",
    2: "stairs",
    3: "table_soccer",
    4: "cycling",
    5: "driving",
    6: "lunch",
    7: "walking",
    8: "working",
}


@dataclass
class Subject:
    """One PPG-DaLiA recording."""

    sid: str
    ppg: np.ndarray  # (n,) wrist PPG at 64 Hz
    acc: np.ndarray  # (n, 3) wrist accelerometer at 32 Hz
    hr: np.ndarray  # (n_windows,) ECG-derived HR, one per 2 s
    activity: np.ndarray  # (n,) activity code, ~4 Hz

    @property
    def duration_s(self) -> float:
        return len(self.ppg) / FS_PPG

    def window_times(self) -> np.ndarray:
        """Centre time (s) of each labelled window."""
        starts = np.arange(len(self.hr)) * STEP_S
        return starts + WINDOW_S / 2.0

    def window_activity(self) -> np.ndarray:
        """Dominant activity code for each labelled window.

        Windows the activity channel cannot cover are marked UNKNOWN
        rather than defaulting to a real code: silently calling them
        "transient" would move motion windows into the rest bucket and
        flatter every estimator's motion score.
        """
        fs_act = len(self.activity) / self.duration_s
        codes = np.full(len(self.hr), UNKNOWN_ACTIVITY, dtype=int)
        for i in range(len(self.hr)):
            a = int(i * STEP_S * fs_act)
            b = int((i * STEP_S + WINDOW_S) * fs_act)
            seg = self.activity[a:b]
            seg = seg[seg >= 0]  # guard: the channel carries occasional -1
            if len(seg):
                codes[i] = np.bincount(seg.astype(int)).argmax()
        return codes


def subject_path(sid: str) -> Path:
    """Locate a subject pickle, tolerating the archive's nesting."""
    matches = list(RAW.rglob(f"{sid}/{sid}.pkl"))
    if not matches:
        raise FileNotFoundError(
            f"no pickle for {sid} under {RAW}. "
            "Run: python scripts/download_dalia.py"
        )
    return matches[0]


def load_subject(sid: str = "S1") -> Subject:
    """Load one subject by id, e.g. 'S1'."""
    with open(subject_path(sid), "rb") as f:
        # The pickles were written under Python 2 and carry latin1 strings.
        d = pickle.load(f, encoding="latin1")

    sig = d["signal"]["wrist"]
    return Subject(
        sid=sid,
        ppg=np.asarray(sig["BVP"], dtype=float).ravel(),
        acc=np.asarray(sig["ACC"], dtype=float).reshape(-1, 3),
        hr=np.asarray(d["label"], dtype=float).ravel(),
        activity=np.asarray(d["activity"], dtype=float).ravel(),
    )


def available_subjects() -> list[str]:
    """Subject ids present on disk, in numeric order."""
    sids = {p.parent.name for p in RAW.rglob("S*/S*.pkl")}
    return sorted(sids, key=lambda s: int(s[1:]))
