"""Find a continuous ECU speed trace in a potentially day-long phone log."""

from dataclasses import dataclass

import numpy as np


_HZ = 10
_MAX_GAP_S = 1.5  # Allow 1 Hz receivers, never interpolate across a recording break.
_CHANGE = 2 * _HZ
# Short windows often cover a single corner that looks similar on many laps.
MIN_SCORE = 0.95
SHORT_MIN_SCORE = 0.985
MIN_MARGIN = 0.025


@dataclass(frozen=True)
class SpeedMatch:
    """Scores are similarities in [0, 1], not probabilities.

    runner_up is the best other peak in the phone log (zero if absent).
    Across files, require the same MIN_MARGIN over every competing score.
    Only an accepted match supplies a usable timestamp.
    """

    start_unix_s: float | None
    score: float
    runner_up: float
    accepted: bool
    reason: str


def _concordance(trace, day):
    """Lin's concordance for each full-length window, in O(n log n).

    Center both streams on the ECU mean. The coefficient is then twice
    their dot product divided by the sum of their squared lengths. A local
    denominator prevents a faster, higher-variance lap winning on amplitude.
    """
    mean = trace.mean()
    x = trace - mean
    y = day - mean
    n = len(x)
    size = 1 << (len(y) + n - 2).bit_length()
    convolution = np.fft.irfft(np.fft.rfft(y, size) * np.fft.rfft(x[::-1], size), size)
    energy = np.cumsum(np.r_[0.0, y * y])
    return 2 * convolution[n - 1:len(y)] / (np.sum(x * x) + energy[n:] - energy[:-n])


def _changes(speed):
    return speed[_CHANGE:] - speed[:-_CHANGE]


def _informative(trace):
    return trace.std() >= 1.0 and _changes(trace).std() >= 0.5


def _scores(trace, day):
    return 0.7 * _concordance(trace, day) + 0.3 * _concordance(_changes(trace), _changes(day))


def _peak(scores):
    """Refine the best lag to sub-sample precision and find its competition."""
    i = int(np.argmax(scores))
    peak = float(scores[i])
    offset = 0.0
    if 0 < i < len(scores) - 1:
        left, right = scores[i - 1], scores[i + 1]
        curvature = 2 * peak - left - right
        if curvature > 1e-12:
            offset = 0.5 * (right - left) / curvature
            peak += 0.25 * offset * (right - left)

    # Adjacent lag samples on the same peak aren't separate candidates.
    slope = np.diff(scores)
    peaks = np.flatnonzero(np.r_[True, slope > 0] & np.r_[slope <= 0, True])
    rivals = peaks[np.abs(peaks - i) >= _HZ]
    runner = float(scores[rivals].max(initial=0))
    return float((i + offset) / _HZ), float(np.clip(peak, 0, 1)), min(1.0, runner)


def _clipped(trace, day, lag):
    """Catch a partial match pinned to a recording boundary.

    Removing one second at either end lets the peak move in both directions.
    A better alignment outside the available interval lacks full coverage.
    """
    i = round(lag * _HZ)
    last = len(day) - len(trace)
    if 0 < i < last:
        return False
    interior = trace[_HZ:-_HZ]
    if not _informative(interior):
        return True
    local = _scores(interior, day[i:i + len(trace)])
    return not 0 <= i + int(np.argmax(local)) - _HZ <= last


def speed_match(ecu_s, ecu_mps, start_s, duration_s, phone_unix_s, phone_mps) -> SpeedMatch:
    """Locate [start_s, start_s + duration_s) on the phone's Unix clock.

    Inputs are finite one-dimensional arrays with strictly increasing times.
    Match speed and two-second speed changes, rewarding braking and acceleration
    timing as well as absolute speed. This estimates one constant clock offset.
    """
    def reject(reason):
        return SpeedMatch(None, 0.0, 0.0, False, reason)

    ecu_s, ecu_mps = np.asarray(ecu_s), np.asarray(ecu_mps)
    phone_unix_s, phone_mps = np.asarray(phone_unix_s), np.asarray(phone_mps)
    if not np.isfinite(start_s):
        return reject("Invalid ECU start time")
    if not np.isfinite(duration_s) or duration_s < 10:
        return reject("Need at least ten seconds of speed data")
    n = int(np.ceil(duration_s * _HZ))
    last = start_s + (n - 1) / _HZ
    if len(ecu_s) < 2 or start_s < ecu_s[0] or last > ecu_s[-1] + 1e-6:
        return reject("ECU speed does not cover the clip")
    lo = np.searchsorted(ecu_s, start_s, side="right") - 1
    hi = np.searchsorted(ecu_s, last)
    if np.any(np.diff(ecu_s[lo:hi + 1]) > _MAX_GAP_S):
        return reject("Gap in ECU speed during the clip")
    trace = np.interp(start_s + np.arange(n) / _HZ, ecu_s, ecu_mps)
    if not _informative(trace):
        return reject("Insufficient variation in ECU speed or acceleration")

    # Split before resampling. Even a very large gap consumes no grid memory.
    cuts = np.r_[0, np.flatnonzero(np.diff(phone_unix_s) > _MAX_GAP_S) + 1, len(phone_unix_s)]
    best_time = None
    best = runner = 0.0
    covered = False
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            continue
        times = phone_unix_s[a:b] - phone_unix_s[a]
        count = int(np.floor(times[-1] * _HZ + 1e-5)) + 1
        if count < n:
            continue
        covered = True
        if np.ptp(phone_mps[a:b]) < 1.0:
            continue
        day = np.interp(np.arange(count) / _HZ, times, phone_mps[a:b])
        lag, score, second = _peak(_scores(trace, day))
        if best_time is None or score > best:
            best_time = float(phone_unix_s[a] + lag)
            clipped = _clipped(trace, day, lag)
            runner = max(best, second)
            best = score
        else:
            runner = max(runner, score)

    if not covered:
        return reject("No continuous phone speed data covering the clip")
    if best_time is None:
        return reject("Insufficient variation in phone speed")
    minimum = SHORT_MIN_SCORE if duration_s < 30 else MIN_SCORE
    if best < minimum:
        return SpeedMatch(None, best, runner, False, f"Speed agreement below {minimum:.3f}")
    if clipped:
        return SpeedMatch(None, best, runner, False, "Best match extends beyond phone coverage")
    if best - runner < MIN_MARGIN:
        return SpeedMatch(None, best, runner, False, "Ambiguous match to multiple phone intervals")
    return SpeedMatch(best_time, best, runner, True, "Distinct speed and acceleration match")
