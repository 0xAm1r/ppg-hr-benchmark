"""A streaming estimator, constrained the way a device would constrain it.

The offline estimators hold an entire recording in memory and slice it
with numpy. A wearable cannot: samples arrive one at a time, RAM is
fixed and small, and there is no going back to re-read the signal.

This implementation accepts samples one by one and holds exactly one
window of history — no whole-signal arrays, no allocation per sample.
It is deliberately a reference for porting, not a fast path: the point
is that every operation here has an obvious C equivalent.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .baseline import HR_MAX_HZ, HR_MIN_HZ
from .data import FS_PPG, STEP_S, WINDOW_S


class StreamingHR:
    """Estimate heart rate from a sample-by-sample PPG stream.

    Memory is bounded by one window of samples plus one FFT buffer,
    both fixed at construction. Feeding a sample is O(1); a window's
    worth of samples triggers one O(n log n) transform.
    """

    def __init__(self, fs: float = FS_PPG, window_s: float = WINDOW_S,
                 step_s: float = STEP_S, nfft: int = 1024):
        self.fs = fs
        self.n = int(window_s * fs)
        self.hop = int(step_s * fs)
        # A power-of-two FFT sized for the device, not the 4096 used
        # offline: resolution costs memory and cycles here.
        self.nfft = nfft

        self._buf: deque[float] = deque(maxlen=self.n)
        self._since_emit = 0

        # Precomputed once, as they would be baked into firmware.
        self._window = np.hanning(self.n)
        freqs = np.fft.rfftfreq(self.nfft, d=1.0 / fs)
        self._band = (freqs >= HR_MIN_HZ) & (freqs <= HR_MAX_HZ)
        self._band_freqs = freqs[self._band]

    @property
    def memory_bytes(self) -> int:
        """Fixed working set, for comparison against a device budget."""
        return (
            self.n * 8            # sample ring buffer
            + self.n * 8          # window coefficients
            + self.nfft * 8       # transform scratch
            + len(self._band_freqs) * 8
        )

    def push(self, sample: float) -> float | None:
        """Feed one sample; return a bpm estimate when a window completes."""
        self._buf.append(float(sample))
        if len(self._buf) < self.n:
            return None

        self._since_emit += 1
        if self._since_emit < self.hop:
            return None
        self._since_emit = 0
        return self._estimate()

    def _estimate(self) -> float:
        x = np.fromiter(self._buf, dtype=float, count=self.n)
        x -= x.mean()  # detrend in place of the offline bandpass
        mag = np.abs(np.fft.rfft(x * self._window, n=self.nfft))
        return float(self._band_freqs[np.argmax(mag[self._band])] * 60.0)

    def run(self, signal: np.ndarray) -> np.ndarray:
        """Convenience: stream a whole signal through, collecting output."""
        return np.array([hr for s in signal if (hr := self.push(s)) is not None])
