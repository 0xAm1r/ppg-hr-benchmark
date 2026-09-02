"""The dumbest possible baseline: bandpass, FFT, take the loudest peak.

This works at rest and falls apart during motion, because arm swing at
walking or running cadence lands squarely inside the plausible heart-rate
band and is often stronger than the pulse itself. That failure is the
point: it is the number every later method has to beat.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .data import FS_PPG, STEP_S, WINDOW_S

# 0.5-4 Hz is 30-240 bpm: the physiological range, generously bounded.
HR_MIN_HZ = 0.5
HR_MAX_HZ = 4.0


def bandpass(x: np.ndarray, fs: float = FS_PPG, order: int = 4) -> np.ndarray:
    """Zero-phase bandpass over the plausible heart-rate band."""
    sos = signal.butter(
        order, [HR_MIN_HZ, HR_MAX_HZ], btype="bandpass", fs=fs, output="sos"
    )
    return signal.sosfiltfilt(sos, x)


def windows(x: np.ndarray, fs: float) -> np.ndarray:
    """Slice into the benchmark's 8 s windows, hopping 2 s."""
    n = int(WINDOW_S * fs)
    hop = int(STEP_S * fs)
    if len(x) < n:
        return np.empty((0, n))
    starts = np.arange(0, len(x) - n + 1, hop)
    return np.stack([x[s : s + n] for s in starts])


def dominant_freq(win: np.ndarray, fs: float, nfft: int = 4096) -> float:
    """Frequency (Hz) of the largest spectral peak inside the HR band."""
    w = win * np.hanning(len(win))
    spec = np.abs(np.fft.rfft(w, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= HR_MIN_HZ) & (freqs <= HR_MAX_HZ)
    return float(freqs[band][np.argmax(spec[band])])


def estimate_hr(ppg: np.ndarray, fs: float = FS_PPG) -> np.ndarray:
    """Per-window heart rate in bpm. One value per 2 s."""
    filtered = bandpass(ppg, fs)
    return np.array(
        [dominant_freq(w, fs) * 60.0 for w in windows(filtered, fs)]
    )


def align(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Trim two per-window series to a common length."""
    n = min(len(pred), len(truth))
    return pred[:n], truth[:n]


def mae(pred: np.ndarray, truth: np.ndarray) -> float:
    """Mean absolute error in bpm — the standard metric for this task."""
    p, t = align(pred, truth)
    return float(np.mean(np.abs(p - t)))
