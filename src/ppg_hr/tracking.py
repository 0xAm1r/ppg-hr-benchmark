"""Heart-rate estimation by tracking spectral peaks over time.

The baseline and the notching estimator both decide each window from
scratch, and both lose to the same failure: during motion the cadence
peak is simply louder than the pulse. Notching tried to delete that
peak and gained 0.09 bpm, because deleting a band also deletes the
pulse whenever the two coincide -- which is exactly when it matters.

The measurement that motivates this module is that the pulse is
usually still *there*. Across subjects, a spectral peak within 5 bpm
of the ECG truth exists in 75-91% of windows, but it is the largest
peak only 35-55% of the time under motion. An oracle picking the best
available peak each window would score 2-4 bpm against a baseline of
30 in motion. The signal is not missing; the selection rule is wrong.

So this module keeps every peak and chooses between them using two
things a single window cannot see:

  * Continuity. Heart rate cannot jump 60 bpm in 2 s, so a candidate
    near the previous estimate is far more plausible than a distant
    one, whatever its amplitude.
  * The accelerometer, as a *penalty* rather than a mask. A candidate
    coinciding with strong wrist motion is discounted, not erased, so
    it can still win when nothing else is credible -- which is what
    happens when the pulse genuinely sits at cadence frequency.

A single tracked trajectory is not enough. Tried alone it produces
violent per-subject swings: one subject's motion error falls from
30.0 to 1.0, while another's rises from 50.5 to 74.8. A lone track
that locks onto cadence stays locked, and does worse than the
memoryless baseline, which at least gets a fresh chance every window.
The fix is to carry several hypotheses at once, score them on
accumulated evidence, and let a better one overtake the leader.

Reference: Zhang, Pi & Liu, TROIKA, IEEE TBME 2015 -- whose durable
contribution is this tracking-and-verification stage, not the spectral
subtraction that gets copied from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .accel import acc_magnitude, spectrum
from .baseline import bandpass, windows
from .data import FS_ACC, FS_PPG, STEP_S, Subject

# Physiological rate of change. A 2 s hop cannot carry a real heart
# rate more than a few bpm. Measured on S1/S5/S6/S7/S9/S11: 8 bpm beats
# 10 by ~3 bpm MAE and 15 by far more -- a wide budget lets a track
# walk onto a neighbouring harmonic one window at a time.
MAX_DRIFT_BPM = 8.0

# How sharply distance from a track is punished. The continuity term is
# 1 / (1 + (drift / MAX_DRIFT_BPM) ** DRIFT_EXPONENT), so a candidate
# one full drift-budget away keeps half its amplitude, and one three
# budgets away keeps a twentieth.
DRIFT_EXPONENT = 2.0

# Multiplier applied to a candidate that coincides with wrist motion.
# Deliberately a discount rather than a veto: the notching experiment
# showed that removing these outright costs more than it saves, because
# the pulse itself is often near cadence during exercise.
#
# It has to be small to do anything. The penalty fights the amplitude
# ratio directly, and a cadence peak is routinely 3x the pulse, so at
# 0.35 the motion peak still wins (0.35 vs 0.33 on the synthetic case
# in the tests). 0.15 overturns ratios up to ~6x while leaving a
# motion-coincident peak able to win when nothing else is credible.
ACC_PENALTY = 0.15

# How close, in bpm, a candidate must be to an accelerometer peak to be
# treated as motion-contaminated. Wider than the 0.10 Hz notch (6 bpm)
# because this only downweights.
ACC_MATCH_BPM = 8.0

# Accelerometer peaks below this fraction of the strongest one are
# ignored: real wrist ACC spectra are full of small peaks, and treating
# them all as cadence penalises most of the heart-rate band.
#
# This is the same trap that sank the notching estimator, and it has to
# be set from real data rather than the synthetic case. At 0.50 there
# are ~4.8 "motion" peaks per window on S1 and 36% of all candidates
# get discounted -- indiscriminate enough to bury the pulse, which is
# precisely how notching lost. 0.90 keeps only a genuinely dominant
# cadence, penalising a few percent of candidates.
ACC_PROMINENCE = 0.90

# Number of competing hypotheses carried. Three covers the usual
# ambiguity -- pulse, cadence, and one harmonic -- without the cost of
# a full lattice.
MAX_TRACKS = 3

# Per-window score decays into a track's accumulated confidence at this
# rate. Low enough that one good window cannot crown a new leader,
# high enough that a track going bad is overtaken within a few seconds.
SCORE_DECAY = 0.7

# What a track earns for surviving a window, before its candidate's
# amplitude is added on top. Zero means leadership is decided by
# amplitude alone.
#
# This is a real, unresolved weakness, and the constant is left here to
# make it visible. Confidence converges to score/(1 - SCORE_DECAY), so
# with amplitude alone a sustained artifact 3x the pulse eventually
# overtakes a correct track (measured on a synthetic ramp: a correct
# 75 bpm track decaying 4.9 -> 3.4 while a 120 bpm artifact climbs past
# it). A floor fixes that case but costs accuracy on real data, and the
# trade is monotonic across six subjects -- overall MAE 18.1 / 19.0 /
# 19.7 / 20.5 / 21.2 / 21.7 as the floor goes 0 / 0.5 / 1 / 2 / 4 / 8,
# against motion MAE 33.3 / 32.6 / 31.9 / 31.6 / 31.1 / 30.8. No
# setting wins both, and none rescues the synthetic case.
#
# Kept at 0 because overall MAE is the headline metric, but this says
# the confidence model is wrong rather than merely untuned: persistence
# and amplitude should not be summed into one comparable quantity.
SURVIVAL_SCORE = 0.0

# A track that cannot find any candidate within its drift budget is
# retired at once, freeing a slot to re-acquire. This is by far the
# most sensitive parameter here: on S1 it is 12.2 MAE at 1, 13.8 at 3
# and 39.5 at 10, and on S7 8.7 / 13.9 / 47.6. A track with no
# candidate in reach has already lost the pulse, and every window it
# coasts afterwards is a window it drifts further from any real peak
# while still outranking the tracks that can see one.
MAX_MISSES = 1


def peaks(mag: np.ndarray) -> np.ndarray:
    """Indices of local maxima in a magnitude spectrum."""
    if len(mag) < 3:
        return np.empty(0, dtype=int)
    interior = (mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])
    return np.flatnonzero(interior) + 1


def candidates(win: np.ndarray, fs: float = FS_PPG) -> tuple[np.ndarray, np.ndarray]:
    """Candidate rates (bpm) and their spectral amplitudes, strongest first."""
    freqs, mag = spectrum(win, fs)
    idx = peaks(mag)
    if not len(idx):
        if not len(mag) or mag.max() <= 0:
            return np.empty(0), np.empty(0)
        idx = np.array([int(np.argmax(mag))])
    order = idx[np.argsort(-mag[idx])]
    return freqs[order] * 60.0, mag[order]


def motion_rates(acc_win: np.ndarray, fs: float = FS_ACC) -> np.ndarray:
    """Rates (bpm) at which this accelerometer window has strong energy."""
    freqs, mag = spectrum(acc_win, fs)
    idx = peaks(mag)
    if not len(idx) or mag.max() <= 0:
        return np.empty(0)
    strong = idx[mag[idx] >= ACC_PROMINENCE * mag.max()]
    return freqs[strong] * 60.0


def _acc_discount(rates: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Multiplier per candidate: ACC_PENALTY where motion coincides, else 1."""
    if not len(motion) or not len(rates):
        return np.ones(len(rates))
    near = np.abs(rates[:, None] - motion[None, :]).min(axis=1) <= ACC_MATCH_BPM
    return np.where(near, ACC_PENALTY, 1.0)


@dataclass
class _Track:
    """One hypothesis about where the heart rate is."""

    rate: float
    confidence: float = 0.0
    misses: int = 0
    history: list[float] = field(default_factory=list)

    def update(self, rate: float, score: float) -> None:
        self.rate = rate
        self.confidence = SCORE_DECAY * self.confidence + score
        self.misses = 0
        self.history.append(rate)

    def miss(self) -> None:
        self.confidence *= SCORE_DECAY
        self.misses += 1


def estimate_hr(subject: Subject, use_acc: bool = False) -> np.ndarray:
    """Per-window heart rate in bpm, by multi-hypothesis peak tracking.

    The accelerometer prior is off by default because it measured
    worse: on S1/S5/S6/S7/S9/S11 it lost to continuity alone on five of
    six subjects (S1 13.7 -> 16.3, S7 13.9 -> 16.0), and only helped on
    S11. That is the same verdict the notching estimator got, from the
    opposite direction -- penalising instead of deleting -- which is
    reason to doubt the premise rather than the implementation.

    Set use_acc=True to measure it anyway; the ablation is the point.
    """
    ppg_wins = windows(bandpass(subject.ppg, FS_PPG), FS_PPG)
    acc_wins = windows(acc_magnitude(subject.acc), FS_ACC) if use_acc else []

    n = len(ppg_wins) if not use_acc else min(len(ppg_wins), len(acc_wins))
    out = np.empty(n)
    tracks: list[_Track] = []

    for i in range(n):
        rates, amps = candidates(ppg_wins[i], FS_PPG)
        if not len(rates):
            out[i] = tracks[0].rate if tracks else 0.0
            continue

        # Normalising per window keeps confidence comparable across
        # windows of very different signal strength.
        weight = amps / amps.max()
        if use_acc:
            weight = weight * _acc_discount(rates, motion_rates(acc_wins[i]))

        if not tracks:
            tracks = [_Track(rate=float(rates[np.argmax(weight)]))]
            tracks[0].update(float(rates[np.argmax(weight)]), float(weight.max()))
            out[i] = tracks[0].rate
            continue

        # Extend every track with its best in-budget candidate. Tracks
        # compete for candidates but do not consume them: two tracks
        # converging on one peak is itself evidence for that peak.
        claimed: set[int] = set()
        for tr in tracks:
            drift = np.abs(rates - tr.rate)
            ok = drift <= MAX_DRIFT_BPM
            if not ok.any():
                tr.miss()
                continue
            cont = 1.0 / (1.0 + (drift / MAX_DRIFT_BPM) ** DRIFT_EXPONENT)
            # Amplitude picks the candidate within this track ...
            score = np.where(ok, weight * cont, -np.inf)
            j = int(np.argmax(score))
            # ... and contributes to leadership only above the floor,
            # bounding how far volume alone can carry a track.
            tr.update(float(rates[j]), SURVIVAL_SCORE + float(score[j]))
            claimed.add(j)

        tracks = [t for t in tracks if t.misses < MAX_MISSES]

        # Spawn a hypothesis on the strongest unclaimed candidate, so a
        # rate that jumped out of every track's reach can still be
        # picked up rather than being invisible until a track dies.
        if len(tracks) < MAX_TRACKS:
            free = [j for j in range(len(rates)) if j not in claimed]
            if free:
                j = max(free, key=lambda k: weight[k])
                # Seeded at zero confidence, NOT at the leader's. A
                # spawned track is by construction the loudest
                # unclaimed peak -- usually the cadence artifact the
                # leader is correctly ignoring. Seeding it near the
                # leader let it win on its first window and put the
                # artifact straight back in the output (S1 13.7 -> 17.8).
                # Starting from zero forces it to out-earn the leader
                # over several windows before it can take over.
                # Seeded at zero: a track that has existed for one
                # window has survived nothing, and must out-persist the
                # incumbent to take over.
                seed = _Track(rate=float(rates[j]))
                seed.update(float(rates[j]), float(weight[j]))
                tracks.append(seed)

        if not tracks:
            tracks = [_Track(rate=float(rates[np.argmax(weight)]))]
            tracks[0].update(float(rates[np.argmax(weight)]), float(weight.max()))

        tracks.sort(key=lambda t: -t.confidence)
        del tracks[MAX_TRACKS:]
        out[i] = tracks[0].rate

    return out


def estimate_hr_with_acc(subject: Subject) -> np.ndarray:
    """Tracking with the accelerometer prior, for ablation."""
    return estimate_hr(subject, use_acc=True)


def oracle_hr(subject: Subject) -> np.ndarray:
    """The best any peak-selection rule could do on this recording.

    Picks, per window, whichever candidate peak is closest to the ECG
    truth. This is not an estimator -- it reads the answer -- but it is
    the ceiling that bounds every method here, and the honest
    denominator for "how much of the available headroom did we take?".
    """
    ppg_wins = windows(bandpass(subject.ppg, FS_PPG), FS_PPG)
    n = min(len(ppg_wins), len(subject.hr))
    out = np.empty(n)
    for i in range(n):
        rates, _ = candidates(ppg_wins[i], FS_PPG)
        if not len(rates):
            out[i] = 0.0
            continue
        out[i] = float(rates[np.argmin(np.abs(rates - subject.hr[i]))])
    return out
