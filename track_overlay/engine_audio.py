"""Locate a video's engine note in a longer, independently sampled RPM log.

Each 200 ms audio frame votes for RPM values whose mechanical orders coincide
with spectral peaks. An order is a multiple of the crankshaft frequency, RPM/60.
Half orders include the firing frequencies of odd-cylinder four-stroke engines.
A fingerprint can be reused against many logs without decoding the video again.
"""

import subprocess
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_RATE = 8000
_FRAME = _RATE // 5
_FFT = _RATE // 2  # 2 Hz frequency bins
_RPM_STEP = 20
_RPM_GRID = np.arange(0, 20001, _RPM_STEP)
_ORDERS = np.arange(0.5, 10.5, 0.5)
_MAX_FRAMES = 1024
_SECTIONS = 4
_MIN_SCORE = 0.20
_EDGE_S = 0.10
_MAX_GAP_S = 0.50
_DISTINCT_S = 0.50


@dataclass(frozen=True)
class AudioFingerprint:
    duration_s: float
    centers_s: np.ndarray
    strength: np.ndarray


@dataclass(frozen=True)
class AudioMatch:
    """ECU seconds at video zero and mean excess peak energy per order.

    Scores are in squared units of local spectral contrast normalized within
    each frame. They are comparable across candidate logs for the same audio,
    with zero indicating no improvement over stationary sound. The runner-up
    excludes the winning half-second neighborhood and defaults to zero when
    there is no distinct competing offset.
    """

    start_s: float
    score: float
    runner_up: float
    accepted: bool
    reason: str
    agreement: int = 0
    windows: int = _SECTIONS


def clearly_better(score: float, runner_up: float) -> bool:
    """Require a gap of at least 0.05 and at least 20% of the winning score."""
    return score - runner_up >= max(0.05, 0.20 * score)


def _smooth(values, radius):
    """Centered moving mean across frequency bins."""
    width = 2 * radius + 1
    padded = np.pad(values, ((0, 0), (radius + 1, radius)), mode="edge")
    total = padded.cumsum(axis=1, dtype=np.float64)
    return ((total[:, width:] - total[:, :-width]) / width).astype(np.float32)


def _peaks(frames):
    # Compare narrow peaks to the nearby spectrum. Squaring the positive
    # contrast favors a few clear tones even when most orders are inaudible.
    tapered = frames * np.hanning(_FRAME).astype(np.float32)
    spectrum = np.log(np.abs(np.fft.rfft(tapered, n=_FFT)) + 1e-4)
    contrast = _smooth(spectrum, 2) - _smooth(spectrum, 16)
    contrast /= np.maximum(0.15, contrast.std(axis=1, keepdims=True))
    return np.maximum(0, contrast) ** 2


def analyze_audio(path, duration_s: float) -> AudioFingerprint:
    """Decode mono sound only. Require at least 10 s and reject silent tracks.

    Use up to ten frames per second, evenly distributed across the full clip.
    Only five seconds of PCM and at most 1,024 spectra are retained, regardless
    of drive length. The returned RPM lookup table is at most 4 MiB.
    """
    if duration_s is None or not np.isfinite(duration_s) or duration_s < 10:
        raise ValueError("Engine matching needs at least 10 seconds of audio.")
    count = min(_MAX_FRAMES, int(duration_s * 10) - 1)
    starts = np.linspace(0, duration_s * _RATE - _FRAME, count).round().astype(int)
    peaks = np.empty((count, _FFT // 2 + 1), dtype=np.float32)
    audible = np.zeros(count, dtype=bool)
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-vn", "-af", f"aresample={_RATE}:async=1:first_pts=0", "-ac", "1",
        "-t", str(duration_s), "-f", "f32le", "pipe:1",
    ]
    base = first = 0
    overlap = np.empty(0, dtype="<f4")
    try:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            while chunk := proc.stdout.read(5 * _RATE * 4):
                samples = np.concatenate((overlap, np.frombuffer(chunk, dtype="<f4")))
                if not np.isfinite(samples).all():
                    raise ValueError("Audio contains invalid samples.")
                # Retain incomplete windows crossing a decode block boundary.
                stop = max(0, len(samples) - _FRAME + 1)
                last = np.searchsorted(starts, base + stop)
                if last > first:
                    frames = sliding_window_view(samples, _FRAME)[starts[first:last] - base]
                    peaks[first:last] = _peaks(frames)
                    audible[first:last] = frames.std(axis=1) > 1e-4  # -80 dBFS
                overlap = samples[stop:]
                base += stop
                first = last
            if proc.wait():
                raise ValueError("No readable audio track for engine matching.")
    except OSError as exc:
        raise ValueError(f"Could not decode audio with FFmpeg ({exc}).") from exc

    if base + len(overlap) < (duration_s - 0.25) * _RATE:
        raise ValueError("Audio does not cover the video duration.")
    if audible.sum() < count / 2:
        raise ValueError("Audio is silent or too quiet for engine matching.")

    # Stationary background tones carry no timing information. Subtract each
    # frequency's mean before combining the engine orders on a common RPM grid.
    peaks[~audible] = 0
    peaks -= peaks.sum(axis=0) / audible.sum()
    peaks[~audible] = 0
    strength = np.zeros((count, len(_RPM_GRID)), dtype=np.float32)
    for order in _ORDERS:
        bins = np.rint(_RPM_GRID * order * _FFT / (60 * _RATE)).astype(int)
        strength += peaks[:, bins]
    strength /= len(_ORDERS)
    strength[:, _RPM_GRID < 400] = 0  # Ignore engine-off readings and DC.
    return AudioFingerprint(float(duration_s), (starts + _FRAME / 2) / _RATE, strength)


def _scores(fingerprint, times_s, rpm, offsets, margin_s=0):
    """Evaluate lags in bounded batches, retaining separate quarter scores."""
    centers = fingerprint.centers_s
    rows = np.flatnonzero((centers >= margin_s) & (centers <= fingerprint.duration_s - margin_s))
    result = np.empty((len(offsets), _SECTIONS))
    for i in range(0, len(offsets), 256):
        sample_times = offsets[i:i + 256, None] + centers[rows]
        revs = np.interp(sample_times, times_s, rpm)
        revs[(revs < 0) | (revs > _RPM_GRID[-1])] = 0
        indices = np.rint(revs / _RPM_STEP).astype(int)
        values = fingerprint.strength[rows, indices]
        for j, section in enumerate(np.array_split(values, _SECTIONS, axis=1)):
            result[i:i + len(values), j] = section.mean(axis=1)
    return result


def _candidates(times_s, duration_s):
    """Only starts covered end to end, tolerating 100 ms of sensor edge jitter."""
    gaps = np.flatnonzero(np.diff(times_s) > _MAX_GAP_S)
    begins = np.r_[times_s[0], times_s[gaps + 1]]
    ends = np.r_[times_s[gaps], times_s[-1]]
    for first, last in zip(begins, ends):
        lower = max(0.0, first - _EDGE_S)
        upper = last + _EDGE_S - duration_s
        if upper >= lower:
            yield np.linspace(lower, upper, int(np.ceil((upper - lower) / 0.05)) + 1)


def _refined_offsets(offsets, scores, ranges):
    # Refine multiple distinct peaks at 5 ms resolution. Refining just the best
    # could mistake a repeated drive for a unique match due to coarse rounding.
    remaining = scores.copy()
    fine = []
    for _ in range(4):
        i = remaining.argmax()
        if not np.isfinite(remaining[i]):
            break
        peak = offsets[i]
        interval = next(r for r in ranges if r[0] <= peak <= r[-1])
        nearby = peak + np.arange(-10, 11) * 0.005
        fine.extend(nearby[(nearby >= interval[0]) & (nearby <= interval[-1])])
        remaining[np.abs(offsets - peak) < _DISTINCT_S] = -np.inf
    return np.asarray(fine)


def _check_timing(fingerprint, times_s, rpm, start):
    """Challenge the winning offset even when the log barely covers the clip.

    Dropping the edges lets each quarter try shifts on either side without
    extrapolating RPM. A partial match pinned to a recording boundary will
    often improve markedly when the search can move past that boundary.
    """
    shifts = np.linspace(-_DISTINCT_S, _DISTINCT_S, 41)
    nearby = _scores(fingerprint, times_s, rpm, start + shifts, margin_s=_DISTINCT_S + _EDGE_S)
    centered = nearby[len(shifts) // 2].mean()
    clipped = centered < 0.95 * nearby.mean(axis=1).max()
    aligned = np.abs(shifts[nearby.argmax(axis=0)]) <= 0.125
    return aligned, clipped


def audio_match(fingerprint: AudioFingerprint, times_s, rpm) -> AudioMatch:
    """Search ECU elapsed time for the full video using a single constant offset.

    Inputs are increasing seconds from the first ECU timestamp and corresponding
    RPM readings. A gap above 500 ms splits the search into independent segments.
    At least three quarters must independently peak within 125 ms of the same
    offset and reach 80% of their own best score. The winning score must also
    reach 30% of the idealized score if each frame could choose its own RPM.
    """
    times_s = np.asarray(times_s, dtype=float)
    rpm = np.asarray(rpm, dtype=float)
    if (times_s.ndim != 1 or times_s.shape != rpm.shape or len(times_s) < 2
            or not np.isfinite(times_s).all() or not np.isfinite(rpm).all()
            or np.any(np.diff(times_s) <= 0)):
        raise ValueError("Expected finite RPM readings at strictly increasing ECU times.")
    ranges = list(_candidates(times_s, fingerprint.duration_s))
    if not ranges:
        return AudioMatch(0, 0, 0, False, "No continuous RPM data covering the full video.")

    offsets = np.concatenate(ranges)
    sections = _scores(fingerprint, times_s, rpm, offsets)
    scores = sections.mean(axis=1)
    refined = _refined_offsets(offsets, scores, ranges)
    sections = np.vstack((sections, _scores(fingerprint, times_s, rpm, refined)))
    offsets = np.concatenate((offsets, refined))
    scores = sections.mean(axis=1)
    best = scores.argmax()
    start = float(offsets[best])
    score = float(scores[best])
    runner_up = float(scores[np.abs(offsets - start) >= _DISTINCT_S].max(initial=0))
    aligned, clipped = _check_timing(fingerprint, times_s, rpm, start)
    support = sections[best] >= np.maximum(_MIN_SCORE, 0.80 * sections.max(axis=0))
    agreement = int((aligned & support).sum())
    # A few coincident peaks can clear the absolute threshold on their own.
    ceiling = fingerprint.strength.max(axis=1).mean()
    if score < max(_MIN_SCORE, 0.30 * ceiling):
        reason = "Weak agreement between engine audio and RPM."
    elif not clearly_better(score, runner_up):
        reason = "Ambiguous engine audio at multiple offsets."
    elif clipped:
        reason = "Engine timing changes when the recording edges are excluded."
    elif agreement < 3:
        reason = "Engine audio and RPM disagree across sections of the video."
    else:
        return AudioMatch(start, score, runner_up, True, "Engine audio matches RPM.", agreement)
    return AudioMatch(start, score, runner_up, False, reason, agreement)
