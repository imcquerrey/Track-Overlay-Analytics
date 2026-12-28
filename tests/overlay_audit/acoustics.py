"""Acoustic cross-checks calibrated to the supplied drive, not a generic TPS meter."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .media import AUDIO_HZ
from .reference import FPS
from .results import Ledger, runs


def audio_integrity(log: Ledger, source, output):
    """Compare on the original time axis. Never auto-align a late soundtrack."""
    width = AUDIO_HZ // 10
    n = min(len(source), len(output))
    # Include the last partial block up to the AAC encoder's tail padding.
    end = n - 80
    indices = np.r_[np.arange(0, end - width, width), end - width]
    if end < width or abs(len(source) - len(output)) > 0.05 * AUDIO_HZ:
        log.check("audio.source", False, "Same audio duration", [len(source), len(output)])
        return
    if not np.isfinite(source).all() or not np.isfinite(output).all():
        log.check("audio.source", False, "Finite audio samples", "Non-finite samples")
        return
    a, b = (sliding_window_view(x, width)[indices].astype(np.float64) for x in (source, output))
    aa, bb = ((x * x).sum(1) for x in (a, b))
    # AAC priming in this fixture starts with about 0.12 s of digital
    # silence. Below -80 dBFS compare silence, not the shape of the noise.
    quiet = aa < width * 1e-8
    similarity = (a * b).sum(1) / np.sqrt(np.maximum(aa * bb, 1e-30))
    gain = np.sqrt(bb / np.maximum(aa, 1e-15))
    bad = (similarity < 0.93) | (gain < 0.80) | (gain > 1.20) | ~np.isfinite(similarity)
    bad[quiet] = bb[quiet] >= width * 1e-8
    if quiet.all():
        log.check("audio.source", False, "An audible source track", "No signal in source")
        return
    spans = [(indices[a] / AUDIO_HZ, (indices[b - 1] + width) / AUDIO_HZ) for a, b in runs(bad)]
    log.check(
        "audio.source",
        not bad.any(),
        "Original engine audio at zero shift, correlation ≥ 0.93 and gain 0.80–1.20 per 100 ms",
        {
            "min_correlation": similarity[~quiet].min(),
            "min_gain": gain[~quiet].min(),
            "max_gain": gain[~quiet].max(),
            "blocks": len(bad),
        },
        spans=spans,
    )


def _spectrum(samples, length, step, fft):
    frames = sliding_window_view(samples, length)[::step] * np.hanning(length).astype(np.float32)
    seconds = (np.arange(len(frames)) * step + length / 2) / AUDIO_HZ
    magnitude = np.abs(np.fft.rfft(frames, n=fft)).astype(np.float32)
    return seconds, magnitude


def engine_lags(samples, indicated_rpm):
    """Sweep engine-order harmonics along the RPM trace in each 25 s period.

    The positions of the peaks in *sound* are independent of the CSV timestamps.
    Return the best signed offset and contrast over distant wrong offsets.
    """
    times = np.arange(len(indicated_rpm)) / FPS
    seconds, magnitude = _spectrum(samples, 1600, 400, 4000)
    values = np.log(magnitude[:, :650] + 1e-4)
    narrow = cv2.GaussianBlur(values, (13, 1), 1.4)
    broad = cv2.GaussianBlur(values, (81, 1), 10)
    power = narrow - broad
    power -= power.mean(0)
    offsets = np.arange(-120, 121) * 0.005
    result = []
    for start in (0, 25, 50, 75):
        where = np.flatnonzero((seconds >= start + 0.65) & (seconds < start + 24.35))
        rpm = np.interp(seconds[where] + offsets[:, None], times, indicated_rpm)
        strengths = np.zeros_like(rpm)
        # Peaks found independently in the original engine audio.
        for order in (1.5, 3.0, 4.5, 6.0, 7.5, 9.0):
            bins = np.rint(rpm * (order / 120.0)).astype(int)
            strengths += power[where, np.clip(bins, 0, power.shape[1] - 1)]
        score = strengths.mean(1) / 6
        index = int(score.argmax())
        lag = float(offsets[index])
        prominence = score[index] - np.median(score[abs(offsets - lag) > 0.25])
        result.append({"from_s": start, "lag_s": lag, "contrast": float(prominence)})
    return result


def lift_events(samples, ref, shown):
    """Check the sharp loss of engine harmonic energy through hard throttle lifts.

    The ECU identifies candidate cuts. Estimate acoustic time separately using a
    change point in the measured 4.5 order band. Wind noise and gear changes make
    absolute throttle percentage from raw loudness alone unreliable.
    """
    times = np.arange(len(ref.rpm)) / FPS
    t, mag = _spectrum(samples, 800, 80, 1600)
    hz = 5 * np.arange(mag.shape[1])
    frequency = np.interp(t, times, ref.rpm) * 4.5 / 60
    mag[np.abs(frequency[:, None] - hz) >= 20] = 0
    energy = 10 * np.log10(1e-10 + (mag * mag).sum(1))
    # A falling half-throttle crossing bracketed by full load and closed throttle.
    full = ref.throttle >= 50
    cuts = np.flatnonzero(full[:-1] & ~full[1:]) + 1
    result = []
    for i in cuts:
        if i < 9 or i + 6 >= len(times) or ref.throttle[i - 9] <= 80 or ref.throttle[i + 6] >= 12:
            continue
        when = times[i]
        window = np.flatnonzero(abs(t - when) < 0.22)
        falls = np.array([energy[j - 16 : j].mean() - energy[j : j + 16].mean() for j in window])
        peak = int(falls.argmax())
        sound = float(t[window[peak]])
        visual = np.flatnonzero((shown[:-1] >= 50) & (shown[1:] < 50)) + 1
        visual = visual[abs(times[visual] - when) <= 0.25]
        crossing = float(times[visual[0]]) if len(visual) == 1 else None
        ok = (
            crossing is not None
            and abs(crossing - sound) <= 0.12
            and falls[peak] >= 5.0
            and shown[i - 9] > 80
            and shown[i + 6] < 12
        )
        result.append(
            {
                "ecu_s": when,
                "audio_s": sound,
                "display_s": crossing,
                "drop_db": float(falls[peak]),
                "ok": bool(ok),
            }
        )
    return result


def order_levels(samples, rpm):
    """Measure the 1.5 and 4.5 order tones in a 100 ms window about each frame."""
    times = np.arange(len(rpm)) / FPS
    pos = np.rint(times * AUDIO_HZ).astype(int)
    windows = sliding_window_view(np.pad(samples, (400, 800)), 800)[pos]
    spectrum = np.abs(np.fft.rfft(windows * np.hanning(800), n=1600)) ** 2
    hz = 5 * np.arange(spectrum.shape[1])
    levels = []
    for order in (1.5, 4.5):
        band = abs(hz - rpm[:, None] * order / 60) < 20
        levels.append(10 * np.log10(1e-10 + (spectrum * band).sum(1)))
    return levels


def check_load(log, source, output, ref, rpm, tps):
    """Compare sustained indicated full load to coasting in similar RPM bands.

    The ratio of two tones is less sensitive to microphone gain than loudness.
    Calibrate on the source's low-TPS intervals and require positive separation
    in each *visible* full-load run. A muted signal has no valid tone ratio.
    """
    times = np.arange(len(rpm)) / FPS
    src_low, src_high = order_levels(source, ref.rpm)
    low, high = order_levels(output, rpm)
    coast = []
    for start in range(2500, 6500, 500):
        mask = (ref.throttle < 8) & (ref.rpm >= start) & (ref.rpm < start + 500)
        if mask.sum() < 15:
            raise ValueError("Not enough coasting data for this load calibration")
        coast.append(np.median((src_high - src_low)[mask]))
    bins = np.clip((rpm // 500).astype(int) - 5, 0, len(coast) - 1)
    contrast = high - low - np.array(coast)[bins]
    log.columns.update(engine_4p5_db=high, load_contrast_db=contrast)
    full = tps >= 95
    lost = full & (high < src_high - 8)
    muted = np.zeros(len(full), bool)
    for i, j in runs(lost):
        if j - i >= 3:
            muted[i:j] = True
    log.mask(
        "audio.full_load_signal",
        muted,
        "No sustained loss of the engine tone (> 8 dB for 3 frames) at visible ≥ 95% throttle",
    )
    events = []
    for i, j in runs(full):
        if j - i < 15:
            continue
        separation = np.median(contrast[i:j])
        events.append(
            {
                "start_s": times[i],
                "end_s": times[j - 1],
                "contrast_db": separation,
                "ok": bool(separation >= 3 and not muted[i:j].any()),
            }
        )
    log.check(
        "audio.full_load",
        len(events) == 5 and all(e["ok"] for e in events),
        "Five sustained ≥ 95% TPS runs, each ≥ 3 dB above the same-RPM coasting tone ratio",
        events,
    )


def check_audio(log: Ledger, source, output, ref, rpm, tps):
    audio_integrity(log, source, output)
    if not np.isfinite(rpm).all() or not np.isfinite(tps).all():
        log.check("audio.rpm", False, "Readable RPM for spectral alignment", "Unreadable dashboard")
        log.check(
            "audio.throttle_lifts", False, "Readable TPS for all lift events", "Unreadable dashboard"
        )
        log.check("audio.full_load", False, "Readable TPS for full-load runs", "Unreadable dashboard")
        return
    check_load(log, source, output, ref, rpm, tps)
    estimates = engine_lags(output, rpm)
    log.check(
        "audio.rpm",
        all(abs(q["lag_s"]) <= 0.12 and q["contrast"] >= 0.10 for q in estimates),
        "Engine harmonics track visible RPM within 120 ms with ≥ 0.10 contrast in each quarter",
        estimates,
    )
    events = lift_events(output, ref, tps)
    log.check(
        "audio.throttle_lifts",
        len(events) == 4 and all(e["ok"] for e in events),
        "4 confirmed full-load cuts. Acoustic drop ≥ 5 dB within 120 ms of visible lift",
        events,
    )
