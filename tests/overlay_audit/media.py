"""Decode a final MP4 with FFmpeg. The oracle never runs inside the renderer."""

import itertools
import json
import subprocess as sp
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .layout import LAYOUTS, Box
from .reference import COUNT, FPS

AUDIO_HZ = 8000
BASE = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "6"]
SCENE_SCALE = "scale=192:72:flags=area"


def _tiles(layout):
    """Pipe native-resolution HUD crops, avoiding 75 GB of full 4K BGR video.

    Keep the FFmpeg packing positions and NumPy extraction slices together.
    Only the unobstructed camera region gets scaled in the decoder.
    """
    filters, positions, slices = [], [], {}
    width = height = 0

    def place(name, x, y):
        nonlocal width, height
        box = getattr(layout, name)
        w, h = (192, 72) if name == "road" else (box.w, box.h)
        filters.append(box.crop() + ("," + SCENE_SCALE if name == "road" else ""))
        positions.append(f"{x}_{y}")
        slices[name] = np.s_[y : y + h, x : x + w]
        width, height = max(width, x + w), max(height, y + h)

    place("minimap", 0, 0)
    x = layout.minimap.w
    place("readouts", x, 0)
    place("road", x, layout.readouts.h)
    place("lap", x, layout.readouts.h + 72)
    place("g_panel", x, layout.readouts.h + 72 + layout.lap.h)
    for name in ("green", "brake", "gear"):
        place(name, width, 0)
    place("tachometer", 0, height)

    n = len(filters)
    graph = (
        f"[0:v:0]split={n}"
        + "".join(f"[s{i}]" for i in range(n))
        + ";"
        + "".join(f"[s{i}]{box}[r{i}];" for i, box in enumerate(filters))
        + "".join(f"[r{i}]" for i in range(n))
        + f"xstack=inputs={n}:layout={'|'.join(positions)}:fill=black[out]"
    )
    return graph, (height, width), slices


@dataclass
class Frames:
    dots: np.ndarray
    readouts: np.ndarray
    lap: np.ndarray
    green: np.ndarray
    tachometer: np.ndarray
    scene: np.ndarray
    track: np.ndarray
    line_count: np.ndarray
    unavailable_label: np.ndarray
    line_overlap: np.ndarray
    marker_count: np.ndarray
    loop_area: np.ndarray
    gear: np.ndarray
    brake: np.ndarray
    g_text: np.ndarray
    g_dot: np.ndarray


def probe(path: Path, expected_height=None, count=COUNT) -> dict:
    info = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
        )
    )
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if len(video) != 1 or len(audio) != 1 or "mp4" not in info["format"]["format_name"]:
        raise ValueError(
            f"Expected an MP4 with one camera stream and one audio stream, "
            f"found {len(video)} video and {len(audio)} audio"
        )
    v, a = video[0], audio[0]
    if v["height"] not in LAYOUTS or v["width"] * 9 != v["height"] * 16:
        raise ValueError(
            f"Expected 3840x2160, 1920x1080 or 1280x720. Found {v['width']}x{v['height']}"
        )
    if expected_height is not None and v["height"] != expected_height:
        raise ValueError(f"Expected {expected_height}p. Found {v['height']}p")
    if abs(float(Fraction(v["avg_frame_rate"])) - FPS) > 0.001:
        raise ValueError("Unexpected video frame rate " + v["avg_frame_rate"])
    # Packet PTS can be out of decode order with B-frames. Inspect presentation order.
    packets = json.loads(
        sp.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_packets",
                "-show_entries",
                "packet=stream_index,pts_time,duration_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )["packets"]
    pts = sorted(float(pkt["pts_time"]) for pkt in packets if pkt["stream_index"] == v["index"])
    times = np.arange(count) / FPS
    if len(pts) != count:
        raise ValueError(f"Expected {count} frame timestamps, found {len(pts)}")
    if not np.allclose(pts, times, rtol=0, atol=0.001):
        raise ValueError(f"Irregular or shifted frame at {np.argmax(abs(times - pts))}")
    ap = [p for p in packets if p["stream_index"] == a["index"]]
    gaps = [
        float(y["pts_time"]) - float(x["pts_time"]) - float(x["duration_time"])
        for x, y in itertools.pairwise(ap)
    ]
    if not gaps or max(map(abs, gaps)) > 0.002:
        raise ValueError("Audio presentation timestamps have gaps or overlaps")
    if (
        abs(float(a["start_time"])) > 0.010
        or abs(float(a["duration"]) - count / FPS) > 0.045
        or abs(float(v["duration"]) - count / FPS) > 0.002
    ):
        raise ValueError(
            f"Bad track timing. Video {v['duration']} s, audio starts at "
            f"{a['start_time']} s and lasts {a['duration']} s"
        )
    return {
        "frames": len(pts),
        "fps": v["avg_frame_rate"],
        "resolution": [v["width"], v["height"]],
        "video_s": float(v["duration"]),
        "audio_s": float(a["duration"]),
        "video_codec": v["codec_name"],
        "audio_codec": a["codec_name"],
    }


def pcm(path: Path, count=COUNT) -> np.ndarray:
    data = sp.check_output(
        [
            *BASE,
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(AUDIO_HZ),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    result = np.frombuffer(data, "<f4")
    if abs(len(result) / AUDIO_HZ - count / FPS) > 0.05 or not np.isfinite(result).all():
        raise ValueError(f"Expected 100 s of decoded audio. Found {len(result) / AUDIO_HZ:.3f} s.")
    return result


def _frames(path, filters, shape, count=COUNT):
    h, w = shape
    cmd = [
        *BASE,
        "-i",
        str(path),
        *filters,
        "-an",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "bgr24",
        "-c:v",
        "rawvideo",
        "-threads:v",
        "1",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    with tempfile.TemporaryFile() as errors, sp.Popen(cmd, stdout=sp.PIPE, stderr=errors) as proc:
        try:
            for i in range(count):
                raw = proc.stdout.read(w * h * 3)
                if len(raw) != w * h * 3:
                    errors.seek(0)
                    raise ValueError(
                        f"Short decode at frame {i} of {count}. "
                        + errors.read(1024).decode(errors="replace")
                    )
                yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            if proc.stdout.read(1):
                raise ValueError(f"Unexpected video after frame {count}")
            if proc.wait(timeout=15) != 0:
                errors.seek(0)
                raise ValueError(errors.read(1024).decode(errors="replace"))
        finally:
            if proc.poll() is None:
                proc.kill()


def source_scenes(path, height=2160, count=COUNT):
    # Compare the exact same region of the original 4K camera at every size.
    road = Box(*(value * 2160 // height for value in LAYOUTS[height].road))
    scene = road.crop() + "," + SCENE_SCALE
    filters = ["-filter_threads", "1", "-vf", scene, "-frames:v", str(count)]
    return np.stack([
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in _frames(path, filters, (72, 192), count)
    ])


def read_marker(image):
    """Find exactly one round, saturated red indicator of the documented scale."""
    mask = cv2.inRange(image, (0, 0, 135), (110, 110, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    factor = len(image) / 360
    candidates = [
        i for i, (_, _, w, h, area) in enumerate(stats) if i and area >= 42 * factor**2
    ]
    if len(candidates) == 1:
        i = candidates[0]
        _, _, w, h, area = stats[i]
        # Small red circles have an antialiased rim and 4:2:0 chroma can
        # extend one sample on each side. Keep the calibrated 4K bounds.
        radius = len(image) / 60
        max_area = 176 if len(image) == 360 else np.pi * (radius + 1) ** 2
        max_span = 17 if len(image) == 360 else 2 * radius + 4
        if (
            72 * factor**2 <= area <= max_area
            and 9 * factor <= w <= max_span
            and 9 * factor <= h <= max_span
            and area / (w * h) > 0.51
        ):
            return centers[i], 1
    return np.array([np.nan, np.nan]), len(candidates)


def course_overlap(packed, template):
    """Fraction of consensus course ink in each frame, independent of ink count."""
    bits = np.packbits(template)
    common = np.bitwise_count(packed & bits).sum(1)
    precision = common / np.maximum(1, np.bitwise_count(packed).sum(1))
    recall = common / max(1, int(template.sum()))
    return np.minimum(precision, recall)


def has_no_fix_label(image):
    # Only accept a visibly labelled outage during an independently measured
    # GPS conflict. A missing dot alone never qualifies.
    side = len(image)
    margin = round(side * 14 / 360)
    strip = image[round(side * 300 / 360) : -round(side * 8 / 360), margin:-margin]
    crop = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    glyph = np.zeros((40, 300), np.uint8)
    size, weight = {360: (0.92, 2), 240: (0.61, 1), 180: (0.4575, 1)}[side]
    cv2.putText(glyph, "GPS UNAVAILABLE", (2, 30), 0, size, 255, weight, cv2.LINE_AA)
    x, y, w, h = cv2.boundingRect(glyph)
    return cv2.matchTemplate(crop, glyph[y : y + h, x : x + w], cv2.TM_CCOEFF_NORMED).max() > 0.78


def enclosed_area(white, marker):
    """How much of the map is enclosed by the circuit in this single frame?"""
    ink = np.asarray(white, np.uint8).copy()
    if np.isfinite(marker).all():
        # The dot itself can cover the entire width of a valid track segment.
        cv2.circle(ink, tuple(np.rint(marker).astype(int)), 10, 255, -1)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    ink = cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(ink, None, (0, 0), 255, flags=4)
    return ink.size - cv2.countNonZero(ink)


def green_fill(strip, *, red_bar=False):
    """Reject a white border, unlit bar or other bright, non-green object."""
    blue, green, red = strip.mean(axis=1).T
    signal = np.where(green > np.maximum(blue, red) + 45, green, 0)
    # A 4:2:0 encoder can drop the chroma of a single leading scanline.
    # Recover just that edge from its luma, only directly above a colored
    # fill. Black panel rows, white borders and disconnected ink don't count.
    lit = np.flatnonzero(signal > 130)
    if len(lit) and lit[0] > 0:
        edge = lit[0] - 1
        r, g = (green, red) if red_bar else (red, green)
        luma = 0.299 * r[edge] + 0.587 * g[edge] + 0.114 * blue[edge]
        nominal = 76 if red_bar else 150
        if abs(luma - nominal) < nominal / 3:
            signal[edge] = 255
    return signal


def g_marker(panel, height=2160):
    """Locate the center of the solid white ball, avoiding the thin white arc."""
    cx, cy, ring = LAYOUTS[height].ring
    reach = ring + 4
    crop = panel[cy - reach : cy + reach + 1, cx - reach : cx + reach + 1]
    mask = cv2.inRange(crop, (226, 226, 226), (255, 255, 255))
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, radius, _, (x, y) = cv2.minMaxLoc(distance)
    if not 11 * ring / 77 <= radius <= 18 * ring / 77:
        return np.full(2, np.nan)
    # The first peak in the distance transform is biased toward a top or
    # left edge when compression erases pixels on the rim. Center on the
    # solid interior of the ball, out of reach of the thinner axis and arc.
    rows, cols = np.nonzero(distance > 0.45 * radius)
    core = (cols - x) ** 2 + (rows - y) ** 2 <= radius ** 2
    return np.array([cols[core].mean() - reach, reach - rows[core].mean()])


def decode(path: Path, height=2160, count=COUNT) -> Frames:
    def empty(*shape):
        return np.empty((count, *shape), np.uint8)

    def images(box):
        return empty(box.h, box.w)

    layout = LAYOUTS[height]
    graph, shape, crop = _tiles(layout)
    filters = ["-filter_complex_threads", "1", "-filter_complex", graph, "-map", "[out]"]
    dots = np.empty((count, 2))
    readouts, lap = images(layout.readouts), images(layout.lap)
    green, brake = empty(layout.green.h), empty(layout.brake.h)
    tachometer = empty(560 if height == 720 else layout.tachometer.w)
    scene, support = empty(72, 192), np.zeros((360, 360), np.uint16)
    counts = np.zeros(count, int)
    labels = np.zeros(count, bool)
    packed = empty(360 * 360 // 8)
    red_counts = np.zeros(count, int)
    area = np.empty(count, int)
    gear = images(layout.gear)
    g_text, g_dot = images(layout.g_text), np.empty((count, 2))
    for i, tile in enumerate(_frames(path, filters, shape, count)):
        mini = tile[crop["minimap"]]
        if height == 2160:
            mini = mini[3:363, 3:363]
        dots[i], red_counts[i] = read_marker(mini)
        labels[i] = has_no_fix_label(mini)
        white = cv2.inRange(mini, (143, 143, 143), (255, 255, 255))
        # Classify ink and read the dot in native pixels first. Map only the
        # measured geometry into 360 px units for common registration/motion tests.
        if height != 2160:
            ratio = 360 / len(mini)
            dots[i] = (dots[i] + 0.5) * ratio - 0.5
            white = cv2.resize(white, (360, 360), interpolation=cv2.INTER_NEAREST_EXACT)
        white[298:] = 0  # status strip below the course
        area[i] = enclosed_area(white, dots[i])
        support += white > 0
        packed[i] = np.packbits(white)
        counts[i] = cv2.countNonZero(white)
        readouts[i] = cv2.cvtColor(tile[crop["readouts"]], cv2.COLOR_BGR2GRAY)
        lap[i] = cv2.cvtColor(tile[crop["lap"]], cv2.COLOR_BGR2GRAY)
        green[i] = green_fill(tile[crop["green"]])
        # Reorder red into the same channel as the green throttle detector.
        brake[i] = green_fill(tile[crop["brake"]][:, :, [0, 2, 1]], red_bar=True)
        gear[i] = cv2.cvtColor(tile[crop["gear"]], cv2.COLOR_BGR2GRAY)
        panel = tile[crop["g_panel"]]
        x, y, w, h = layout.g_text
        g_text[i] = cv2.cvtColor(panel[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        g_dot[i] = g_marker(panel, height)
        strip = tile[crop["tachometer"]]
        tachometer[i] = (strip[:, 1:-1] if height == 720 else strip).mean(axis=(0, 2))
        scene[i] = cv2.cvtColor(tile[crop["road"]], cv2.COLOR_BGR2GRAY)
    track = support > count * 0.55
    return Frames(
        dots,
        readouts,
        lap,
        green,
        tachometer,
        scene,
        track,
        counts,
        labels,
        course_overlap(packed, track),
        red_counts,
        area,
        gear,
        brake,
        g_text,
        g_dot,
    )
