"""Accelerometer-informed heart-rate estimation.

The naive estimator fails because arm swing modulates the optical path
at cadence frequencies that sit inside the plausible heart-rate band,
often more strongly than the pulse. The accelerometer sees that motion
and nothing else — it is blind to the pulse. So peaks that appear in
both spectra are motion, and can be suppressed before picking a peak.

This is the core idea behind TROIKA (Zhang, Pi & Liu, IEEE TBME 2015),
without its sparse-reconstruction machinery: a deliberately simple
version, so the gain from the idea itself is visible before any
extra complexity is added.
"""

from __future__ import annotations

import numpy as np

from .baseline import HR_MAX_HZ, HR_MIN_HZ, bandpass, windows
from .data import FS_ACC, FS_PPG, Subject

# How wide a notch to carve around each motion peak, in Hz. Tuned on
# S1/S7/S11: 0.15 Hz removed 38 spectral bins per peak and, with the
# permissive threshold below, wiped out ~65% of the heart-rate band.
NOTCH_HZ = 0.10

# A motion peak is only worth suppressing if it dominates the
# accelerometer spectrum. Real wrist ACC is full of small peaks — at
# 0.3 this notched 8.5 of them per window even while sitting still,
# destroying the pulse along with the noise.
MOTION_PROMINENCE = 0.95


def spectrum(win: np.ndarray, fs: float, nfft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude spectrum of one window, restricted to the HR band."""
    w = win * np.hanning(len(win))
    mag = np.abs(np.fft.rfft(w, n=nfft))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    band = (freqs >= HR_MIN_HZ) & (freqs <= HR_MAX_HZ)
    return freqs[band], mag[band]


def acc_magnitude(acc: np.ndarray) -> np.ndarray:
    """Collapse three axes to one motion signal.

    Wrist orientation changes during activity, so no single axis
    reliably carries the cadence; the vector magnitude is orientation
    independent. The mean is removed to drop the gravity component.
    """
    mag = np.linalg.norm(acc, axis=1)
    return mag - mag.mean()


def motion_frequencies(acc_win: np.ndarray, fs: float = FS_ACC) -> np.ndarray:
    """Frequencies where this accelerometer window has prominent energy."""
    freqs, mag = spectrum(acc_win, fs)
    if not len(mag) or mag.max() <= 0:
        return np.empty(0)
    peak = mag.max()
    # Local maxima above the prominence threshold.
    is_peak = np.r_[False, (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:]), False]
    return freqs[is_peak & (mag >= MOTION_PROMINENCE * peak)]


def estimate_hr(subject: Subject) -> np.ndarray:
    """Per-window heart rate in bpm, suppressing motion frequencies.

    PPG and ACC are sampled at different rates (64 Hz and 32 Hz on the
    Empatica E4), so the two are windowed independently over the same
    wall-clock spans and compared in the frequency domain, where the
    rate difference no longer matters.
    """
    ppg_wins = windows(bandpass(subject.ppg, FS_PPG), FS_PPG)
    acc_wins = windows(acc_magnitude(subject.acc), FS_ACC)

    n = min(len(ppg_wins), len(acc_wins))
    out = np.empty(n)

    for i in range(n):
        freqs, mag = spectrum(ppg_wins[i], FS_PPG)
        mag = mag.copy()
        for f in motion_frequencies(acc_wins[i]):
            mag[np.abs(freqs - f) <= NOTCH_HZ] = 0.0
        # If motion swamped the whole band, fall back to the raw peak
        # rather than reporting an arbitrary frequency.
        if mag.max() <= 0:
            _, mag = spectrum(ppg_wins[i], FS_PPG)
        out[i] = freqs[np.argmax(mag)] * 60.0

    return out
