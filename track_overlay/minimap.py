"""GPS minimap. The course is a visual reference, never a constraint on the car."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

# A sparse fix stream is fine. Never interpolate a trip across a recording gap
# or a position jump beyond racing speed plus a few metres of receiver error.
MAX_GAP_S = 1.25
MAX_SPEED_MPS = 120.0
GPS_ERROR_M = 4.0
METRES_PER_DEGREE = 111320.0

# Retain the fractional part of slow movement until OpenCV rasterizes the
# line or circle. Whole-pixel rounding can make the dot appear to stutter.
SHIFT = 4
SUBPIXELS = 1 << SHIFT


def _project(latitude, longitude):
    """Local east/south coordinates so both pixels and metres increase downwards."""
    valid = (np.abs(latitude) <= 90) & (np.abs(longitude) <= 180)
    if not np.any(valid):
        return np.full((len(latitude), 2), np.nan)
    lat0 = np.median(latitude[valid])
    lon0 = longitude[np.flatnonzero(valid)[0]]
    east = ((longitude - lon0 + 180) % 360 - 180) * np.cos(np.deg2rad(lat0))
    xy = np.column_stack((east, lat0 - latitude)) * METRES_PER_DEGREE
    xy[~valid] = np.nan
    return xy


def _fixes(t, xy, gps_mps, frame_t, ecu_mps):
    """Interpolate only continuous fixes and flag a stale position during motion."""
    dt = np.diff(t)
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    connected = (dt <= MAX_GAP_S) & (distance <= MAX_SPEED_MPS * dt + GPS_ERROR_M)

    # Exact fixes remain usable at a gap boundary. An isolated location with
    # no plausible connection on either side is not a trustworthy fix.
    right = np.searchsorted(t, frame_t, side="right").clip(1, len(t) - 1)
    left = right - 1
    linked = np.r_[False, connected] | np.r_[connected, False]
    valid = (
        connected[left]
        | ((frame_t == t[left]) & linked[left])
        | ((frame_t == t[right]) & linked[right])
    )
    valid &= (frame_t >= t[0]) & (frame_t <= t[-1])
    position = np.column_stack([np.interp(frame_t, t, v) for v in xy.T])

    # Distance along the measured path handles a U-turn or spin. Straight-line
    # displacement between the ends of the window would classify it as a stop.
    arc = np.r_[0.0, np.cumsum(np.where(connected, distance, 0.0))]
    start = np.maximum(frame_t - 0.25, t[0])
    end = np.minimum(frame_t + 0.25, t[-1])
    travel = np.interp(end, t, arc) - np.interp(start, t, arc)
    ground_mps = travel / np.maximum(end - start, 1e-6)
    speed = np.fmax(np.abs(ecu_mps), np.abs(np.interp(frame_t, t, gps_mps)))
    # Allow minor jitter at rest and slow crawls. At road speed we only need
    # evidence that the fix is updating, not precise agreement with wheel speed.
    stale = (speed > 0.65) & (ground_mps < np.minimum(1.0, speed * 0.6))
    position[~valid | stale] = np.nan
    return position, connected


def _course(t, xy, laps, connected, start, end):
    """Prefer one uninterrupted, closed lap in the clip, retaining slow corners."""
    # RaceChrono leaves the lap number blank before the first crossing.
    starts_first = ~np.isfinite(laps[:-1]) & (laps[1:] == 1)
    changes = np.flatnonzero((np.diff(laps) == 1) | starts_first) + 1
    candidates = []
    for a, b in itertools.pairwise(changes):
        if t[a] > end or t[b] < start or not np.all(connected[a:b]):
            continue
        if not np.all(laps[a:b] == laps[a]) or laps[a] < 1:
            continue
        path = xy[a : b + 1]
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        if length < 20 or np.linalg.norm(path[0] - path[-1]) > max(10, 0.05 * length):
            continue
        # A short trim may contain only part of a lap. Prefer a clean flying
        # lap over a lengthy trip through the pits that straddles the trim.
        candidates.append((t[a] < start or t[b] > end, t[b] - t[a], a, b))
    if not candidates:
        return None
    _, _, a, b = min(candidates)
    return xy[a : b + 1]


def _draw_course(canvas, points, closed, scale):
    if len(points) < 2:
        return
    pixels = np.rint(points * SUBPIXELS).astype(np.int32)
    cv2.polylines(
        canvas, [pixels], closed, (255, 255, 255), max(1, round(2 * scale)), cv2.LINE_AA, SHIFT
    )
    if not closed:
        return
    # Draw the start/finish tick perpendicular to the first few metres.
    offsets = points - points[0]
    forward = np.flatnonzero(np.linalg.norm(offsets, axis=1) > 4 * scale)
    if forward.size:
        dx, dy = offsets[forward[0]]
        normal = np.array([-dy, dx]) * (10 * scale / np.hypot(dx, dy))
        a, b = (tuple(np.rint(points[0] + sign * normal).astype(int)) for sign in (-1, 1))
        width = max(1, round(scale))
        cv2.line(canvas, a, b, (0, 0, 0), width + 2, cv2.LINE_AA)
        cv2.line(canvas, a, b, (255, 255, 255), width, cv2.LINE_AA)


@dataclass
class Minimap:
    background: np.ndarray
    markers: np.ndarray
    scale: float

    def draw(self, frame, index, anchor="topleft"):
        """Composite the static course and the fix at the current frame timestamp."""
        size = len(self.background)
        margin = round(18 * self.scale)
        height, width = frame.shape[:2]
        if min(height, width) < size + margin:
            return
        anchor = (anchor or "").lower()
        x = width - size - margin if anchor in ("topright", "bottomright") else margin
        y = height - size - margin if anchor in ("bottomleft", "bottomright") else margin
        roi = frame[y : y + size, x : x + size]
        cv2.addWeighted(roi, 0.35, self.background, 0.65, 0.0, dst=roi)
        marker = self.markers[index]
        if np.isfinite(marker).all():
            center = tuple(np.rint(marker * SUBPIXELS).astype(int))
            radius = max(2, round(4 * self.scale))
            cv2.circle(roi, center, (radius + 1) * SUBPIXELS, (0, 0, 0), -1, cv2.LINE_AA, SHIFT)
            cv2.circle(roi, center, radius * SUBPIXELS, (0, 0, 255), -1, cv2.LINE_AA, SHIFT)
        else:
            label = "GPS UNAVAILABLE"
            font_size = 0.61 * self.scale
            weight = max(1, round(1.4 * self.scale))
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_size, weight)
            origin = ((size - w) // 2, size - round(16 * self.scale))
            cv2.rectangle(
                roi,
                (origin[0] - 6, origin[1] - h - 6),
                (origin[0] + w + 6, origin[1] + 6),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                roi,
                label,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_size,
                (54, 192, 255),
                weight,
                cv2.LINE_AA,
            )


def build_minimap(data, frame_t, ecu_mps, scale):
    """Prepare one fixed viewport for the synchronized clip and its full course."""
    size = round(240 * scale)
    canvas = np.full((size, size, 3), 20, np.uint8)
    cv2.rectangle(canvas, (0, 0), (size - 1, size - 1), (80, 80, 80), max(1, round(scale)))
    missing = Minimap(canvas, np.full((len(frame_t), 2), np.nan), scale)
    if not len(frame_t):
        return missing

    # The day log may span many sessions. Include one lap's context on
    # either side, using the same ten-minute limit as the lap timer.
    clock = data["t_unix"]
    # RaceChrono can export calculated channels more often than GPS fixes.
    # A row with no receiver channels is not a failed fix. Retain incomplete
    # receiver rows so invalid coordinates still break the path.
    receiver = (np.isfinite(data["gps_lat"]) | np.isfinite(data["gps_lon"]) |
                np.isfinite(data["gps_speed_mps"]))
    indices = np.flatnonzero(receiver & (clock >= frame_t[0] - 600) & (clock <= frame_t[-1] + 600))
    indices = indices[np.argsort(clock[indices], kind="stable")]
    if len(indices) > 1:
        indices = indices[np.r_[np.diff(clock[indices]) > 0, True]]
    if len(indices) < 2:
        return missing
    t = clock[indices]
    xy = _project(data["gps_lat"][indices], data["gps_lon"][indices])
    markers, connected = _fixes(t, xy, data["gps_speed_mps"][indices], frame_t, ecu_mps)
    course = _course(t, xy, data["lap_number"][indices], connected, frame_t[0], frame_t[-1])
    visible = np.isfinite(markers).all(axis=1)
    extent = markers[visible]
    if course is not None:
        extent = np.vstack((extent, course))
    if not len(extent):
        return missing

    lo, hi = extent.min(axis=0), extent.max(axis=0)
    # Keep a parked car's few centimetres of jitter from filling the panel.
    pixels_per_metre = (size - 2 * round(10 * scale)) / max(50, (hi - lo).max())
    origin = (lo + hi) * 0.5
    markers = (markers - origin) * pixels_per_metre + size / 2
    if course is not None:
        _draw_course(canvas, (course - origin) * pixels_per_metre + size / 2, True, scale)
    else:
        # A partial route must not acquire a shortcut across a GPS outage.
        edges = np.flatnonzero(np.diff(np.r_[False, visible, False])).reshape(-1, 2)
        for a, b in edges:
            _draw_course(canvas, markers[a:b], False, scale)
    return Minimap(canvas, markers, scale)
