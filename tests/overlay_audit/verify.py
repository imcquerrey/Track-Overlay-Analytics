"""End-to-end assertions for the bundled drive, based solely on public artifacts."""

import subprocess as sp
from pathlib import Path

import cv2
import numpy as np

from . import media
from .acoustics import check_audio
from .display import accelerations, bars, dashboard, gear_number, read_lap, vertical_bar
from .layout import LAYOUTS
from .motion import check_map
from .reference import COUNT, ECU_ZERO, RC_ZERO, TIMES, Reference, digest, reference
from .results import Ledger


def compare_scenes(log, actual, source):
    def difference(a, b):
        return cv2.absdiff(a, b).mean((1, 2))

    error = difference(actual, source)
    log.columns["camera_mae"] = error
    log.mask(
        "camera.content",
        error > 4.0,
        "Camera view matches the corresponding original frame (MAE ≤ 4)",
        {"max_mae": error.max()},
    )
    # A static road view can survive the neighbor test after a single dropped
    # frame. Compare frame-to-frame change to the corresponding original too.
    change = difference(actual[1:], actual[:-1])
    source_change = difference(source[1:], source[:-1])
    repeat = (change < 0.15) & (source_change > 0.35)
    log.mask(
        "camera.repeated",
        np.r_[False, repeat],
        "No duplicate camera frame where the source image visibly changes",
        {"minimum_change": change.min(), "minimum_source_change": source_change.min()},
    )
    # A repeated, dropped, or nearby-but-wrong source frame can retain a low MAE.
    # Require its neighbor to be a materially better match to call it a slip.
    nearest = np.full(len(error), np.inf)
    offsets = np.zeros(len(error), int)
    for delta in range(1, min(13, len(error))):
        for offset, ix, iy in (
            (-delta, slice(delta, None), slice(None, -delta)),
            (delta, slice(None, -delta), slice(delta, None)),
        ):
            score = difference(actual[ix], source[iy])
            offsets[ix] = np.where(score < nearest[ix], offset, offsets[ix])
            nearest[ix] = np.minimum(score, nearest[ix])
    better = error - nearest
    log.columns["camera_best_offset_frames"] = np.where(better > 0.45, offsets, 0)
    log.mask(
        "camera.timing",
        better > 0.45,
        "No better match by > 0.45 gray levels within ±12 frames",
        {"largest_neighbor_advantage": better.max()},
    )


def check_clock(log, images, laps, height=2160):
    seconds, residual = read_lap(images, height)
    elapsed = TIMES - np.r_[0.0, laps][np.searchsorted(laps, TIMES, side="right")]
    error = abs(seconds - elapsed)
    log.columns.update(shown_lap_s=seconds, rc_lap_s=elapsed)
    log.mask(
        "hud.lap_clock",
        ~np.isfinite(seconds) | (error > 0.00050001),
        "Timer agrees to the nearest millisecond with the RaceChrono lap clock",
        {
            "resets_s": laps.tolist(),
            "max_glyph_residual": residual.max(),
            "peak_error_ms": 1000 * np.max(error[np.isfinite(error)], initial=0.0),
            "unreadable": int(np.sum(~np.isfinite(seconds))),
        },
    )


def check_g_force(log, frames, ref, height=2160):
    """Missing lateral data must be marked, while real readings match the phone."""
    observations = accelerations(frames.g_text, height)
    total = np.hypot(ref.lateral_g, ref.longitudinal_g)
    for name, source in (
        ("lateral", ref.lateral_g),
        ("longitudinal", ref.longitudinal_g),
        ("total", total),
    ):
        values, placeholder = observations[name]
        known = np.isfinite(source)
        delta = abs(values - source)
        problem = np.where(known, ~np.isfinite(values) | (delta > 0.005001), ~placeholder)
        log.columns["shown_" + name + "_g"] = values
        log.columns["rc_" + name + "_g"] = source
        log.mask(
            "hud." + name + "_g",
            problem,
            "RaceChrono within 0.005 g or an explicit missing value",
            {
                "missing_source_frames": int((~known).sum()),
                "peak_error_g": np.max(delta[np.isfinite(delta)], initial=0.0),
            },
        )
    # The outer ring indicates 1.8 g. Ignore the unmeasured axis and
    # require a readable ball on all frames. Compression may shift its center.
    shown = frames.g_dot * 1.8 / LAYOUTS[height].ring[2]
    reference_g = np.column_stack((ref.lateral_g, ref.longitudinal_g))
    error = np.linalg.norm(np.where(np.isfinite(reference_g), shown - reference_g, 0.0), axis=1)
    log.mask(
        "hud.g_meter",
        (error > 0.08) | ~np.isfinite(shown).all(1),
        "G-force ball tracks the measured axes to within 0.08 g",
        {"peak_error_g": np.max(error[np.isfinite(error)], initial=0.0)},
    )


def check_dashboard(log, frames, ref: Reference, height=2160):
    decoded = dashboard(frames.readouts, height)
    decoded["gear"] = gear_number(frames.gear, height)
    readings = {name: pair[0] for name, pair in decoded.items()}
    tach, green = bars(frames.green, frames.tachometer)
    for name, values, expected, tolerance, units in [
        ("rpm", readings["rpm"], ref.rpm, 0.5, "RPM"),
        ("mph", readings["mph"], ref.mph, 0.05, "mph"),
        ("throttle", readings["throttle"], ref.throttle, 0.5, "percentage points"),
        ("gear", readings["gear"], ref.gear, 0.0, "gears"),
        ("brake_bar", vertical_bar(frames.brake), ref.brake, 0.65, "percentage points"),
        ("tachometer", tach, ref.rpm, 50.0, "RPM"),
        ("green_bar", green, ref.throttle, 0.65, "percentage points"),
    ]:
        delta = abs(values - expected)
        bad = (delta > tolerance + 1e-6) | ~np.isfinite(values)
        detail = {
            "peak_error": np.max(delta[np.isfinite(delta)], initial=0.0),
            "unreadable": int(np.sum(~np.isfinite(values))),
        }
        if bad.any():
            j = np.flatnonzero(bad)[0]
            detail.update(first_expected=expected[j], first_observed=values[j], first_s=TIMES[j])
        if name in decoded:
            detail["max_glyph_residual"] = decoded[name][1].max()
            log.columns["ecu_" + name] = expected
        log.columns["shown_" + name] = values
        log.mask(
            "hud." + name, bad, f"All {COUNT} frames within {tolerance:g} {units} of Haltech", detail
        )
    # A specific, easily interpreted alarm for throttle polarity mistakes.
    closed, loaded = ref.throttle < 8.0, ref.throttle > 85.0
    opposite = (closed & ((readings["throttle"] > 85.0) | (green > 85.0))) | (
        loaded & ((readings["throttle"] < 8.0) | (green < 8.0))
    )
    log.mask(
        "hud.open_vs_closed",
        opposite,
        "Neither TPS display can indicate full load while coasting or vice versa",
        {"low_frames": closed.sum(), "high_frames": loaded.sum()},
    )
    check_clock(log, frames.lap, ref.laps, height)
    check_g_force(log, frames, ref, height)
    return readings


def verify(log: Ledger, root: Path, video: Path, session: str, expected_height=None):
    """Keep observations and expected data separate throughout decoding."""
    source = root / (session + ".mp4")
    log.info.update(
        output=video.name, source=source.name, ecu_start_s=ECU_ZERO, phone_start_unix=RC_ZERO
    )
    log.info["output_sha256"] = digest(video)
    ref = reference(root, session)
    size = f"{expected_height}p" if expected_height else "720p, 1080p or 2160p"
    expected = f"100 s, one camera ({size}) and one audio stream, continuous PTS"
    try:
        header = media.probe(video, expected_height)
    except (ValueError, LookupError, sp.CalledProcessError, ZeroDivisionError) as exc:
        log.check("media.container", False, expected, str(exc))
        raise
    log.check("media.container", True, expected, header)
    height = header["resolution"][1]
    frames = media.decode(video, height)
    compare_scenes(log, frames.scene, media.source_scenes(source, height))
    readings = check_dashboard(log, frames, ref, height)
    check_map(log, frames, ref)
    check_audio(log, media.pcm(source), media.pcm(video), ref, readings["rpm"], readings["throttle"])
