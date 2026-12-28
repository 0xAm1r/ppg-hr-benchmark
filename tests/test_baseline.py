"""Sanity checks for the baseline estimator, using synthetic signals.

These do not need the dataset: a clean sinusoid at a known frequency is
enough to catch windowing, scaling and off-by-one errors before real
data is involved.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ppg_hr import baseline
from ppg_hr.data import FS_PPG, STEP_S, WINDOW_S


def synth(bpm: float, seconds: float, fs: float = FS_PPG) -> np.ndarray:
    t = np.arange(0, seconds, 1.0 / fs)
    return np.sin(2 * np.pi * (bpm / 60.0) * t)


def test_recovers_known_rate():
    """A clean 75 bpm sinusoid should come back as 75 bpm."""
    est = baseline.estimate_hr(synth(75.0, 60.0))
    assert len(est) > 0
    assert np.allclose(est, 75.0, atol=1.0), est[:5]


def test_window_count_matches_labelling():
    """One estimate per STEP_S, after one full WINDOW_S has elapsed."""
    seconds = 60.0
    est = baseline.estimate_hr(synth(75.0, seconds))
    expected = int((seconds - WINDOW_S) / STEP_S) + 1
    assert len(est) == expected, (len(est), expected)


def test_windows_shorter_than_one_window():
    """Too-short input yields no estimates rather than raising."""
    assert len(baseline.estimate_hr(synth(75.0, 4.0))) == 0


def test_bandpass_rejects_out_of_band():
    """A 0.05 Hz drift is attenuated; the in-band pulse survives."""
    t = np.arange(0, 60, 1.0 / FS_PPG)
    drift = 10.0 * np.sin(2 * np.pi * 0.05 * t)
    pulse = np.sin(2 * np.pi * 1.25 * t)
    out = baseline.bandpass(drift + pulse)
    # Drift dominates the raw signal but must not dominate the filtered one.
    assert np.std(out) < np.std(drift + pulse)
    est = baseline.estimate_hr(drift + pulse)
    assert np.allclose(est, 75.0, atol=1.5), est[:5]


def test_mae_and_align():
    """MAE trims to the shorter series and averages absolute error."""
    pred = np.array([60.0, 70.0, 80.0, 90.0])
    truth = np.array([62.0, 68.0, 80.0])
    assert baseline.mae(pred, truth) == 4.0 / 3.0


def test_motion_artifact_defeats_baseline():
    """The documented failure: a strong cadence tone captures the peak.

    This is the premise of the whole project, so it is worth pinning:
    when arm swing at 2 Hz (120 bpm) is stronger than a 75 bpm pulse,
    the naive estimator locks onto the artifact.
    """
    t = np.arange(0, 60, 1.0 / FS_PPG)
    pulse = np.sin(2 * np.pi * 1.25 * t)
    cadence = 3.0 * np.sin(2 * np.pi * 2.0 * t)
    est = baseline.estimate_hr(pulse + cadence)
    assert np.allclose(est, 120.0, atol=1.0), est[:5]


def test_score_separates_rest_and_motion():
    """Scoring splits error by activity and never scores an absent condition."""
    from ppg_hr.data import Subject
    from ppg_hr.evaluate import score

    n = 10
    # Activity channel is 4 Hz; windows are 8 s hopping 2 s.
    activity = np.concatenate([np.full(4 * 12, 1), np.full(4 * 12, 7)])
    subj = Subject(
        sid="TEST",
        ppg=np.zeros(int(64 * 24)),
        acc=np.zeros((int(32 * 24), 3)),
        hr=np.full(n, 70.0),
        activity=activity,
    )
    pred = np.full(n, 75.0)  # a constant 5 bpm error everywhere
    r = score(subj, pred)
    assert np.isclose(r.mae_overall, 5.0)
    assert np.isclose(r.mae_rest, 5.0)
    assert np.isclose(r.mae_motion, 5.0)
    assert "sitting" in r.per_activity and "walking" in r.per_activity


def test_absent_condition_is_nan_not_zero():
    """A subject who never moves must not score 0.0 for motion."""
    from ppg_hr.data import Subject
    from ppg_hr.evaluate import score

    n = 5
    subj = Subject(
        sid="TEST",
        ppg=np.zeros(int(64 * 18)),
        acc=np.zeros((int(32 * 18), 3)),
        hr=np.full(n, 70.0),
        activity=np.full(4 * 18, 1),  # sitting throughout
    )
    r = score(subj, np.full(n, 75.0))
    assert np.isnan(r.mae_motion), r.mae_motion
    assert np.isclose(r.mae_rest, 5.0)


def test_accel_notching_suppresses_a_clean_cadence_tone():
    """The mechanism works on an ideal signal — which is not the claim.

    A single strong cadence tone, exactly the shape the notch expects,
    is recovered. Real wrist accelerometer spectra are nothing like
    this: on PPG-DaLiA the method matches the baseline and no better
    (see README). This test pins the mechanism, not its usefulness.
    """
    from ppg_hr import accel
    from ppg_hr.data import FS_ACC, Subject

    seconds = 60.0
    t_ppg = np.arange(0, seconds, 1.0 / FS_PPG)
    t_acc = np.arange(0, seconds, 1.0 / FS_ACC)

    pulse = np.sin(2 * np.pi * 1.25 * t_ppg)
    cadence = 3.0 * np.sin(2 * np.pi * 2.0 * t_ppg)
    swing = np.sin(2 * np.pi * 2.0 * t_acc)
    acc = np.stack([swing, 0.5 * swing, 9.81 + 0.2 * swing], axis=1)

    subj = Subject(
        sid="TEST",
        ppg=pulse + cadence,
        acc=acc,
        hr=np.full(27, 75.0),
        activity=np.full(int(4 * seconds), 7.0),
    )

    # The baseline locks onto the cadence; notching must not.
    assert np.allclose(baseline.estimate_hr(subj.ppg), 120.0, atol=1.0)

    est = accel.estimate_hr(subj)
    # A tone this clean is suppressed even by the narrow production notch.
    assert not np.allclose(est, 120.0, atol=1.0), est[:5]



def test_uncovered_windows_are_not_counted_as_rest():
    """Windows the activity channel cannot cover must not dilute the rest score.

    Labelling them 0 ("transient") would quietly move motion windows
    into the rest bucket and flatter every estimator.
    """
    from ppg_hr.data import UNKNOWN_ACTIVITY, Subject
    from ppg_hr.evaluate import score

    n = 20
    subj = Subject(
        sid="TEST",
        ppg=np.zeros(int(64 * 18)),
        acc=np.zeros((int(32 * 18), 3)),
        hr=np.full(n, 70.0),
        activity=np.full(4 * 18, 7.0),  # walking, but covers only some windows
    )
    codes = subj.window_activity()
    assert (codes == UNKNOWN_ACTIVITY).any(), "expected uncovered windows"
    assert not (codes == 0).any(), "uncovered windows must not become 'transient'"

    r = score(subj, np.full(n, 75.0))
    # Every covered window is walking, so there is no rest condition at all.
    assert np.isnan(r.mae_rest), r.mae_rest
    assert np.isclose(r.mae_motion, 5.0)


def test_streaming_matches_offline_estimator():
    """The device-shaped estimator must agree with the offline one.

    A port that silently drifts from the reference is worse than no
    port, so this pins them together on a clean signal. The tolerance
    reflects the smaller FFT the streaming version uses.
    """
    from ppg_hr.streaming import StreamingHR

    sig = synth(75.0, 60.0)
    offline = baseline.estimate_hr(sig)
    online = StreamingHR(nfft=4096).run(sig)

    assert len(online) == len(offline)
    assert np.allclose(offline, online, atol=1.0), (offline[:5], online[:5])


def test_streaming_emits_on_exact_window_boundaries():
    from ppg_hr.streaming import StreamingHR

    estimator = StreamingHR()
    samples = synth(75, WINDOW_S + 2 * STEP_S)
    emitted = [i for i, x in enumerate(samples, 1) if estimator.push(x) is not None]
    assert emitted == [estimator.n + i * estimator.hop for i in range(3)]


def test_streaming_memory_is_bounded():
    """Working set must not grow with signal length."""
    from ppg_hr.streaming import StreamingHR

    est = StreamingHR()
    before = est.memory_bytes
    for s in synth(75.0, 120.0):
        est.push(s)
    assert est.memory_bytes == before
    assert len(est._buf) == est.n


def test_tracking_delays_but_does_not_prevent_a_cadence_capture():
    """Documents a known weakness: a sustained loud artifact still wins.

    The baseline locks onto a 120 bpm artifact 3x the 75 bpm pulse
    immediately. Tracking holds the correct rate for several windows
    after the artifact appears -- which is the mechanism working -- but
    confidence converges to score/(1 - SCORE_DECAY), so a persistently
    louder peak overtakes the true track in the end.

    This pins the real behaviour rather than the desired behaviour. See
    SURVIVAL_SCORE in tracking.py: the floor that fixes this case costs
    accuracy on every real subject, so the trade is currently refused.
    """
    from ppg_hr import tracking
    from ppg_hr.data import FS_ACC, Subject

    seconds = 90.0
    t_ppg = np.arange(0, seconds, 1.0 / FS_PPG)
    t_acc = np.arange(0, seconds, 1.0 / FS_ACC)

    pulse = np.sin(2 * np.pi * 1.25 * t_ppg)
    # Cadence starts only after the tracker has settled on the pulse.
    cadence = 3.0 * np.sin(2 * np.pi * 2.0 * t_ppg) * (t_ppg > 30.0)
    swing = np.sin(2 * np.pi * 2.0 * t_acc) * (t_acc > 30.0)
    acc = np.stack([swing, 0.5 * swing, 9.81 + 0.2 * swing], axis=1)

    subj = Subject(
        sid="TEST",
        ppg=pulse + cadence,
        acc=acc,
        hr=np.full(42, 75.0),
        activity=np.full(int(4 * seconds), 7.0),
    )

    # The baseline is captured from the very first window it appears.
    base = baseline.estimate_hr(subj.ppg)
    assert np.allclose(base[-5:], 120.0, atol=1.0)

    est = tracking.estimate_hr(subj)
    # Tracking is still correct where the pulse is alone ...
    assert np.allclose(est[10], 75.0, atol=2.0), est[:14]
    # ... and survives the artifact's onset for at least a window,
    # which the memoryless baseline does not.
    onset = int(30.0 / 2.0) - 4  # first window containing cadence
    assert np.allclose(est[onset + 1], 75.0, atol=2.0), est[onset:onset + 6]
    # But it does not hold indefinitely. Asserted so that fixing it
    # fails this test loudly rather than passing unnoticed.
    assert np.allclose(est[-1], 120.0, atol=2.0), est[-5:]


def test_tracking_retires_a_stale_track_immediately():
    """MAX_MISSES must stay at 1: a coasting track is the worst failure.

    A track with no candidate inside its drift budget has already lost
    the pulse. Letting it coast measured catastrophically worse (S7:
    8.7 bpm at 1 miss, 13.9 at 3, 47.6 at 10), because it keeps
    outranking tracks that can still see a real peak.
    """
    from ppg_hr import tracking

    assert tracking.MAX_MISSES == 1


def test_tracking_follows_a_real_rate_change():
    """A genuine ramp must be tracked, not suppressed by continuity."""
    from ppg_hr import tracking
    from ppg_hr.data import FS_ACC, Subject

    seconds = 120.0
    t = np.arange(0, seconds, 1.0 / FS_PPG)
    # 60 -> 100 bpm over two minutes: well inside the drift budget.
    bpm = 60.0 + 40.0 * (t / seconds)
    ppg = np.sin(2 * np.pi * np.cumsum(bpm / 60.0) / FS_PPG)
    acc = np.zeros((int(FS_ACC * seconds), 3))

    subj = Subject(
        sid="TEST", ppg=ppg, acc=acc,
        hr=np.full(57, 80.0), activity=np.full(int(4 * seconds), 1.0),
    )
    est = tracking.estimate_hr(subj)
    assert est[0] < 70.0, est[:5]
    assert est[-1] > 90.0, est[-5:]


def test_oracle_bounds_every_estimator():
    """The oracle is a ceiling: no real estimator may beat it."""
    from ppg_hr import tracking
    from ppg_hr.data import FS_ACC, Subject

    rng = np.random.default_rng(0)
    seconds = 60.0
    t = np.arange(0, seconds, 1.0 / FS_PPG)
    ppg = np.sin(2 * np.pi * 1.2 * t) + 0.5 * rng.standard_normal(len(t))
    subj = Subject(
        sid="TEST", ppg=ppg,
        acc=np.zeros((int(FS_ACC * seconds), 3)),
        hr=np.full(27, 72.0), activity=np.full(int(4 * seconds), 1.0),
    )
    oracle = tracking.oracle_hr(subj)
    n = min(len(oracle), len(subj.hr))
    o_mae = np.abs(oracle[:n] - subj.hr[:n]).mean()
    for pred in (baseline.estimate_hr(subj.ppg), tracking.estimate_hr(subj)):
        assert o_mae <= np.abs(pred[:n] - subj.hr[:n]).mean() + 1e-9
