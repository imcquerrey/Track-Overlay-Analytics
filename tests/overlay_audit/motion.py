"""Register the *white track*, then independently check movement of the red dot."""

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .reference import FPS
from .results import Ledger, runs


def length(v):
    return np.linalg.norm(v, axis=-1)


def register(course, track):
    """Find north-up scale and translation without using the red marker.

    The same GPS course can be drawn with different padding or smoothing. Fit
    one constrained similarity transform for the whole race, never per frame.
    """
    if not 2300 < track.sum() < 16000:
        raise ValueError(
            f"Cannot identify the 360 px white track. Found {int(track.sum())} white pixels."
        )
    outer = cv2.distanceTransform((~track).astype(np.uint8), cv2.DIST_L2, 5)
    inside = cv2.distanceTransform(track.astype(np.uint8), cv2.DIST_L2, 5)
    costs = np.minimum(outer, 12.0) - 0.45 * np.minimum(inside, 3.0)
    middle = 0.5 * (course.min(0) + course.max(0))
    samples = course[::3] - middle
    base = 330 / np.ptp(course, axis=0).max()
    origin = np.array([base, 180.0, 180.0])
    for delta, steps in [((0.024, 4.0, 4.0), 6), ((0.005, 0.8, 0.8), 4), ((0.001, 0.2, 0.2), 3)]:
        grid = np.arange(-steps, steps + 1)
        choices = origin + np.stack(np.meshgrid(grid, grid, grid), -1).reshape(-1, 3) * delta
        scores = []
        for block in np.array_split(choices, 8):
            coords = np.rint(samples[None] * block[:, None, 0:1] + block[:, None, 1:]).astype(int)
            u, v = coords.transpose(2, 0, 1)
            scores.extend(costs[v.clip(0, 359), u.clip(0, 359)].mean(1))
        origin = choices[np.argmin(scores)]
    scale = origin[0]
    shift = origin[1:] - scale * middle
    path = course * scale + shift
    pts = np.rint(path).astype(int).clip(0, 359)
    distances = outer[pts[:, 1], pts[:, 0]]
    return scale, shift, distances, outer


def moving_stalls(dots, gps_xy, expected, valid):
    """Detect an actual plateau, including a frozen point with codec jitter.

    Repeated pixels are unavoidable at 30 fps. Require corroborating path length
    rather than endpoints, so a hairpin or a reversal cannot look like a stop.
    """
    problem = np.zeros(len(dots), dtype=bool)
    arc = np.r_[0, np.cumsum(np.nan_to_num(length(np.diff(gps_xy, axis=0))))]
    # Grow a contiguous window while the dot stays in a 1.55 px box. A
    # variable duration also catches a long slow crawl with subpixel jitter.
    start = 0
    for end in range(len(dots)):
        if not valid[end]:
            start = end + 1
            continue
        while start < end and length(np.ptp(dots[start : end + 1], axis=0)) >= 1.55:
            start += 1
        if end - start < 4 or arc[end] - arc[start] < 2.5:
            continue
        # A reversal can travel several metres within the same couple of pixels.
        if length(np.ptp(expected[start : end + 1], axis=0)) >= 2.5:
            problem[start : end + 1] = True
    return problem


def plateaus(dots, gps_xy, expected, valid):
    """Give exact repeated-pixel spans alongside the wider detector windows."""
    repeated = valid[1:] & valid[:-1] & (np.rint(dots[1:]) == np.rint(dots[:-1])).all(1)
    output = []
    for i, j in runs(repeated):
        path = length(np.diff(gps_xy[i : j + 1], axis=0)).sum()
        if j - i >= 5 and path >= 2.5 and length(np.ptp(expected[i : j + 1], axis=0)) >= 2.5:
            output.append(
                {"first_s": i / FPS, "last_s": j / FPS, "gps_metres": path, "frames": j - i + 1}
            )
    return output


def motion_checks(log: Ledger, dots, expected, gps_xy, available):
    """Use the same kinematic tests for real frames and adversarial trajectories."""
    valid = available & np.isfinite(dots).all(1)
    frozen = moving_stalls(dots, gps_xy, expected, valid)
    exact = plateaus(dots, gps_xy, expected, valid)
    log.mask(
        "map.motion",
        frozen,
        "No fixed marker over ≥ 2.5 m and ≥ 2.5 px of resolvable GPS motion",
        {"repeated_pixels": exact[:12]},
    )
    step = length(np.diff(dots, axis=0))
    ground = length(np.diff(expected, axis=0))
    jump = valid[1:] & valid[:-1] & (step > np.maximum(4.0, 2.0 + 2 * ground))
    log.mask(
        "map.jumps",
        np.r_[False, jump],
        "No uncorroborated marker jumps",
        {"maximum_step_px": np.max(step[valid[1:] & valid[:-1]], initial=0.0)},
    )
    # Direction is local and Cartesian. No assumption of monotonically
    # increasing lap progress or an exemption for any named corner.
    reversed_motion = np.zeros(len(dots), bool)
    for width in (8, 12, 18, 30):
        if width >= len(dots):
            continue
        a = dots[width:] - dots[:-width]
        b = expected[width:] - expected[:-width]
        ok = sliding_window_view(valid, width + 1).all(1)
        reversed_motion[width:] |= ok & (length(b) > 3.0) & ((a * b).sum(1) < -0.20 * length(b) ** 2)
    log.mask(
        "map.direction", reversed_motion, "Marker follows GPS direction, including a genuine reversal"
    )

    # A smoothly delayed dot can follow the right path and stay inside the GPS
    # accuracy radius. Check signed displacement along the local GPS tangent,
    # in seconds. Require persistent movement plus a resolvable pixel disparity.
    k = 4
    if len(dots) >= 24 + 2 * k:
        velocity = (expected[2 * k :] - expected[: -2 * k]) * (FPS / (2 * k))
        speed_px = length(velocity)
        delta = dots[k:-k] - expected[k:-k]
        projected = (delta * velocity).sum(1) / np.maximum(speed_px, 1e-8)
        lag = -projected / np.maximum(speed_px, 1e-8)
        support = sliding_window_view(valid, 2 * k + 1).all(1) & (speed_px >= 6.0)
        late = (lag > 0.140) & (projected < -1.4)
        early = (lag < -0.140) & (projected > 1.4)
        bad_timing = np.zeros(len(dots), bool)
        for side in (late, early):
            for start, end in runs(sliding_window_view(side & support, 18).sum(1) >= 15):
                bad_timing[start + k : end + k + 17] = True
        timing = np.full(len(dots), np.nan)
        timing[k:-k] = np.where(support, lag, np.nan)
        log.columns["map_lag_s"] = timing
        log.mask(
            "map.timing",
            bad_timing,
            "No persistent lead or lag over 140 ms on moving, resolvable fixes",
            {
                "checked_frames": int(support.sum()),
                "median_lag_s": np.median(lag[support]) if support.any() else None,
            },
        )


def check_map(log: Ledger, frames, ref):
    dots = frames.dots
    present = np.isfinite(dots).all(1)
    conflict = ref.unavailable
    normal = ~conflict
    log.columns.update(
        dot_x=dots[:, 0],
        dot_y=dots[:, 1],
        gps_mps=ref.gps_mps,
        gps_east_m=ref.gps_xy[:, 0],
        gps_south_m=ref.gps_xy[:, 1],
    )
    log.mask(
        "gps.source_conflict",
        conflict,
        "Moving ECU with negligible phone motion is unverified GPS, never a confirmed stop",
        {"unverified_s": conflict.sum() / FPS},
        warning=True,
    )
    log.mask(
        "map.visibility",
        normal & (~present | frames.unavailable_label | (frames.marker_count != 1)),
        "One distinct red dot and no unavailable label on each trustworthy fix",
    )
    log.mask(
        "map.stale_fix",
        conflict & (present | ~frames.unavailable_label | (frames.marker_count != 0)),
        "During a source conflict, clearly flag GPS unavailable and withhold the false position",
    )
    log.mask(
        "map.track",
        (frames.line_count < 2300) | (frames.line_count > 16000) | (frames.line_overlap < 0.72),
        "Stable course outline with ≥ 72% pixel agreement in every frame",
        {"minimum_overlap": np.min(frames.line_overlap)},
    )
    log.mask(
        "map.closed_loop",
        frames.loop_area < 12000,
        "The Grange outline encloses at least 12,000 pixels on every frame",
        {"minimum_enclosed_pixels": frames.loop_area.min()},
    )
    try:
        scale, shift, distances, field = register(ref.course, frames.track)
    except ValueError as error:
        log.check("map.registration", False, "A registerable racing line", str(error))
        return
    log.check(
        "map.registration",
        np.percentile(distances, 90) <= 5.0,
        "At least 90% of the independent full GPS lap lies within 5 px of the white line",
        {
            "scale_px_per_m": scale,
            "translation_px": shift.tolist(),
            "p90_error_px": np.percentile(distances, 90),
        },
    )
    expected = ref.gps_xy * scale + shift
    # Check the unbounded prediction: clamping to the edge can hide a
    # clipped corner even when the dot appears to be on a white line.
    outside = normal & ((expected < 0.0) | (expected >= 360.0)).any(1)
    log.mask(
        "map.bounds",
        outside,
        "Every trustworthy fix fits the visible minimap",
        {
            "x_extent_px": [np.nanmin(expected[:, 0]), np.nanmax(expected[:, 0])],
            "y_extent_px": [np.nanmin(expected[:, 1]), np.nanmax(expected[:, 1])],
        },
    )
    diff = length(expected - dots)
    valid = normal & present
    log.columns.update(
        gps_expected_x=expected[:, 0], gps_expected_y=expected[:, 1], map_error_m=diff / scale
    )
    log.mask(
        "map.position",
        valid & (diff > 8.0 * scale),
        "Displayed position within 8 m of the registered fix (about twice reported GPS accuracy)",
        {
            "p95_error_m": np.percentile(diff[valid], 95) / scale if valid.any() else None,
            "max_error_m": np.max(diff[valid], initial=0.0) / scale,
        },
    )
    coords = np.rint(np.nan_to_num(dots)).astype(int).clip(0, 359)
    off = field[coords[:, 1], coords[:, 0]]
    # A diverging GPS path (e.g. driving off track) takes priority over snapping.
    on_track = np.rint(expected).astype(int).clip(0, 359)
    edge = field[on_track[:, 1], on_track[:, 0]]
    log.mask(
        "map.line_distance",
        valid & (off > np.maximum(6.0, edge + 3.0)),
        "A marker over the route unless GPS independently places the car off the line",
    )
    stopped = valid & (ref.mph < 1.0) & (ref.gps_mps < 0.45)
    drift = np.zeros(len(dots), bool)
    for i, j in runs(stopped):
        if j - i < 9:
            continue
        # Compare both the full halt and short sections in case of GPS drift.
        for k in range(i, j - 8):
            end = min(j, k + 15)
            if (
                length(np.ptp(ref.gps_xy[k:end], axis=0)) <= 0.4
                and length(np.ptp(dots[k:end], axis=0)) > 2.0
            ):
                drift[k:end] = True
        if length(np.ptp(ref.gps_xy[i:j], axis=0)) <= 0.4 and length(np.ptp(dots[i:j], axis=0)) > 2.0:
            drift[i:j] = True
    log.mask(
        "map.stopped",
        drift,
        "No false marker travel while both logs confirm a stop",
        {"confirmed_stop_frames": int(stopped.sum())},
    )
    motion_checks(log, dots, expected, ref.gps_xy, normal)
