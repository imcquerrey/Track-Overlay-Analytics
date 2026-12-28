"""Build an independent, time-indexed reference from the unmodified source logs."""

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 30000 / 1001
COUNT = 2997
TIMES = np.arange(COUNT) / FPS
FULL_COUNT = 2998  # The untrimmed MP4 has one more frame than the manual 100 s cut.
# The fixture is the full 100 s trimmed session. Keep the source anchors outside
# the renderer's configuration so a shared offset mistake cannot pass the test.
ECU_ZERO = 244.560 - 20.400 - 0.900
RC_ZERO = 1766252300.670104
# The old full-day correlation selected a different stint. Keep it as a
# negative control for stale fixes, and for auditing pre-matching exports.
LEGACY_RC_ZERO = 1766268925.2540438
SESSION = "session_20251220_093244_grange_v3.csv"
DIGESTS = {
    "GX010055.mp4": "9e5240ce974e03e93a4fa396aea83d8f42cf8c9056465a7631aaaa84b21e2e9e",
    "GX010055.csv": "badb8bff1fa317b5467457a3ddd2289810bea8fc8a10ed5b1502e4b6dedb7f4d",
    SESSION: "573aca83304a5b967058657d7951d1f6fc6878292651ca15ae3b1bb86643348c",
}


@dataclass
class Reference:
    rpm: np.ndarray
    mph: np.ndarray
    throttle: np.ndarray
    gear: np.ndarray
    brake: np.ndarray
    lateral_g: np.ndarray
    longitudinal_g: np.ndarray
    gps_xy: np.ndarray  # east and south, metres relative to a fixed nearby origin
    gps_mps: np.ndarray
    course: np.ndarray  # independent full GPS lap for map registration
    laps: np.ndarray  # times at which the lap clock resets
    unavailable: np.ndarray


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_inputs(root: Path, session: str) -> None:
    if session not in {"GX010055", "GX010056"}:
        raise ValueError("This calibration only covers the two bundled, identical samples.")
    for name, expected in DIGESTS.items():
        path = root / name.replace("GX010055", session)
        if digest(path) != expected:
            raise ValueError(f"Unrecognized source {path.name}. Recalibrate against the original data.")


def haltech(path: Path, times: np.ndarray):
    """NSP 1.1. The exported channels update on different rows.

    The public overlay displays a value linearly filled by row, then interpolated
    in time. Reproduce that observable convention with NumPy only. The source
    header and fixture units fix the scales, regardless of the maximum seen.
    """
    names = ["Log Time"]
    rows = []
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row in csv.reader(handle):
            if not row:
                continue
            if row[0].startswith("Channel :"):
                names.append(row[0].partition(":")[2].strip())
            elif re.fullmatch(r"\d\d:\d\d:\d\d\.\d{3}", row[0]):
                rows.append(row)
    if not rows:
        raise ValueError("Missing Haltech timestamps")

    def seconds(stamp):
        hh, mm, ss = stamp.split(":")
        return int(hh) * 3600 + int(mm) * 60 + float(ss)

    clock = np.array([seconds(row[0]) for row in rows])
    clock -= clock[0]
    if np.any(np.diff(clock) <= 0):
        raise ValueError("The reference ECU clock must be strictly increasing")

    def channel(label):
        col = names.index(label)
        values = np.array([float(row[col]) if row[col] else np.nan for row in rows])
        indices = np.flatnonzero(np.isfinite(values))
        if not len(indices) or times.min() < clock[indices[0]] or times.max() > clock[indices[-1]]:
            raise ValueError(f"Insufficient log coverage for {label}")
        filled = np.interp(np.arange(len(clock)), indices, values[indices])
        if label == "Brake Pressure Front":
            # The red pressure gauge uses a display scale with 40% headroom.
            filled = filled * (100 / (1.4 * np.percentile(filled, 99.7)))
        return np.interp(times, clock, filled)

    return (
        channel("RPM"),
        channel("Vehicle Speed") * 0.0621371,
        np.clip(channel("Throttle Position") / 10, 0, 100),
        np.trunc(channel("Gear")),
        np.clip(channel("Brake Pressure Front"), 0, 100),
    )


def gps_conflict(mph, mps, xy):
    """Do not mistake a stale fix for a stopped vehicle or invent coordinates."""
    bad = ~np.isfinite(xy).all(axis=1) | ~np.isfinite(mps) | ~np.isfinite(mph)
    # Short windows avoid declaring a car stopped just because it turned back.
    radius = max(1, round(FPS * 0.25))
    a = np.maximum(0, np.arange(len(xy)) - radius)
    b = np.minimum(len(xy) - 1, np.arange(len(xy)) + radius)
    arc = np.r_[0.0, np.cumsum(np.nan_to_num(np.linalg.norm(np.diff(xy, axis=0), axis=1)))]
    ground = (arc[b] - arc[a]) * FPS / np.maximum(1, b - a)
    # Require a material disagreement in like units, so a genuine slow
    # crawl is not rejected merely for being slower than 1 m/s.
    reported = np.maximum(np.abs(mph) * 0.44704, np.abs(mps))
    return bad | ((reported > 0.65) & (ground < np.minimum(1.0, 0.60 * reported)))


def reference(root: Path, session="GX010055", *, ecu=ECU_ZERO, phone=RC_ZERO, count=COUNT) -> Reference:
    check_inputs(root, session)
    times = np.arange(count) / FPS
    rpm, mph, throttle, gear, brake = haltech(root / (session + ".csv"), ecu + times)
    # Read RaceChrono v3's actual GPS speed column, not the duplicate calculated
    # channel. Retain a second on either side to check for gaps at clip edges.
    frame = pd.read_csv(
        root / SESSION, skiprows=12, header=None, usecols=[0, 2, 10, 11, 13, 16, 18], dtype=float
    )
    frame = frame.loc[frame[0].between(phone - 1, phone + 101)]
    # At the start line RaceChrono records a second sample at the same
    # timestamp with the new lap number. Use that row for the clock.
    frame = frame.loc[~frame[0].duplicated(keep="last")]
    clock, lap, latitude, longitude, speed, lat_g, lon_g = frame.to_numpy().T
    clock -= phone
    if (
        len(clock) < 2
        or np.any(np.diff(clock) <= 0)
        or clock[0] > 0
        or clock[-1] < times[-1]
        or np.max(np.diff(clock)) > 0.25
    ):
        raise ValueError("RaceChrono reference has discontinuous or insufficient time coverage")
    local = np.column_stack(
        ((longitude + 117.17) * 111320 * np.cos(np.deg2rad(34.62)), (34.62 - latitude) * 111320)
    )
    xy = np.column_stack([np.interp(times, clock, axis) for axis in local.T])
    mps = np.interp(times, clock, speed)
    course = local[lap == (35 if phone == LEGACY_RC_ZERO else 1)]
    resets = clock[1:][np.diff(np.nan_to_num(lap, nan=0)) > 0]
    corr = np.corrcoef(mps, mph)[0, 1]
    if not np.isfinite(corr) or corr < 0.93 or len(course) < 600 or len(resets) != 2:
        raise ValueError(f"Cannot verify RaceChrono segment (speed correlation {corr:.3f})")
    lateral, longitudinal = (np.interp(times, clock, axis) for axis in (lat_g, lon_g))
    if not np.isfinite(longitudinal).all() or (not np.isfinite(lateral[times > 16]).all()):
        raise ValueError("Unexpected missing RaceChrono accelerations after pit exit")
    return Reference(
        rpm,
        mph,
        throttle,
        gear,
        brake,
        lateral,
        longitudinal,
        xy,
        mps,
        course,
        resets,
        gps_conflict(mph, mps, xy),
    )
