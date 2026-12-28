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

from .reference import COUNT, FPS, TIMES

AUDIO_HZ = 8000
BASE = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "6"]
SCENE = "crop=1920:720:960:780,scale=192:72:flags=area"
# Coordinates describe visible controls in the bundled default 3840x2160 layout.
# Pack the map, readouts, green fill, tachometer, camera view and lap time in
# one small image. This avoids piping 75 GB of full 4K BGR frames through Python.
BOXES = [
    ("crop=364:364:24:24", "0_0"),  # map
    ("crop=550:68:3032:1730", "364_0"),  # numbers
    ("crop=18:444:3780:1684", "914_0"),  # throttle
    ("crop=1122:10:2676:1596", "0_444"),  # tachometer
    (SCENE, "364_68"),
    ("crop=330:50:36:1826", "364_140"),  # lap clock
    ("crop=448:230:688:1840", "364_200"),  # G meter
    ("crop=18:444:2676:1684", "934_0"),  # brake
    ("crop=148:128:3168:1856", "960_0"),  # gear
]
N = len(BOXES)
POSITIONS = "|".join(pos for _, pos in BOXES)
TILES = (
    f"[0:v:0]split={N}"
    + "".join(f"[s{i}]" for i in range(N))
    + ";"
    + "".join(f"[s{i}]{box}[r{i}];" for i, (box, _) in enumerate(BOXES))
    + "".join(f"[r{i}]" for i in range(N))
    + f"xstack=inputs={N}:layout={POSITIONS}:fill=black[out]"
)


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


def probe(path: Path) -> dict:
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
    if (v["width"], v["height"]) != (3840, 2160):
        raise ValueError(f"Expected 3840x2160. Found {v['width']}x{v['height']}")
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
    if len(pts) != COUNT:
        raise ValueError(f"Expected {COUNT} frame timestamps, found {len(pts)}")
    if not np.allclose(pts, TIMES, rtol=0, atol=0.001):
        raise ValueError(f"Irregular or shifted frame at {np.argmax(abs(TIMES - pts))}")
    ap = [p for p in packets if p["stream_index"] == a["index"]]
    gaps = [
        float(y["pts_time"]) - float(x["pts_time"]) - float(x["duration_time"])
        for x, y in itertools.pairwise(ap)
    ]
    if not gaps or max(map(abs, gaps)) > 0.002:
        raise ValueError("Audio presentation timestamps have gaps or overlaps")
    if (
        abs(float(a["start_time"])) > 0.010
        or abs(float(a["duration"]) - COUNT / FPS) > 0.045
        or abs(float(v["duration"]) - COUNT / FPS) > 0.002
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


def pcm(path: Path) -> np.ndarray:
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
    if abs(len(result) / AUDIO_HZ - COUNT / FPS) > 0.05 or not np.isfinite(result).all():
        raise ValueError(f"Expected 100 s of decoded audio. Found {len(result) / AUDIO_HZ:.3f} s.")
    return result


def _frames(path, source_only):
    filters = (
        ["-filter_threads", "1", "-vf", SCENE, "-frames:v", str(COUNT)]
        if source_only
        else ["-filter_complex_threads", "1", "-filter_complex", TILES, "-map", "[out]"]
    )
    h, w = (72, 192) if source_only else (454, 1122)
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
            for i in range(COUNT):
                raw = proc.stdout.read(w * h * 3)
                if len(raw) != w * h * 3:
                    errors.seek(0)
                    raise ValueError(
                        f"Short decode at frame {i} of {COUNT}. "
                        + errors.read(1024).decode(errors="replace")
                    )
                yield np.frombuffer(raw, np.uint8).reshape(h, w, 3)
            if proc.stdout.read(1):
                raise ValueError(f"Unexpected video after frame {COUNT}")
            if proc.wait(timeout=15) != 0:
                errors.seek(0)
                raise ValueError(errors.read(1024).decode(errors="replace"))
        finally:
            if proc.poll() is None:
                proc.kill()


def source_scenes(path):
    return np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in _frames(path, True)])


def read_marker(image):
    """Find exactly one round, saturated red indicator of the documented scale."""
    mask = cv2.inRange(image, (0, 0, 135), (110, 110, 255))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = [i for i, (_, _, w, h, area) in enumerate(stats) if i and area >= 42]
    if len(candidates) == 1:
        i = candidates[0]
        _, _, w, h, area = stats[i]
        if 72 <= area <= 176 and 9 <= w <= 17 and 9 <= h <= 17 and area / (w * h) > 0.51:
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
    crop = cv2.cvtColor(image[300:352, 14:346], cv2.COLOR_BGR2GRAY)
    glyph = np.zeros((40, 300), np.uint8)
    cv2.putText(glyph, "GPS UNAVAILABLE", (2, 30), 0, 0.92, 255, 2, cv2.LINE_AA)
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


def green_fill(strip):
    """Reject a white border, unlit bar or other bright, non-green object."""
    blue, green, red = strip.mean(axis=1).T
    return np.where(green > np.maximum(blue, red) + 45, green, 0)


def g_marker(panel):
    """Locate the center of the solid white ball, avoiding the thin white arc."""
    mask = cv2.inRange(panel[64:227, 237:400], (226, 226, 226), (255, 255, 255))
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, radius, _, (x, y) = cv2.minMaxLoc(distance)
    if not 11 <= radius <= 18:
        return np.full(2, np.nan)
    return np.array([x - 81.0, 81.0 - y])  # x is lateral, y is positive upward


def decode(path: Path) -> Frames:
    def empty(*shape):
        return np.empty((COUNT, *shape), np.uint8)

    dots = np.empty((COUNT, 2))
    readouts, lap = empty(68, 550), empty(50, 330)
    green, tachometer = empty(444), empty(1122)
    scene, support = empty(72, 192), np.zeros((360, 360), np.uint16)
    counts = np.zeros(COUNT, int)
    labels = np.zeros(COUNT, bool)
    packed = empty(360 * 360 // 8)
    red_counts = np.zeros(COUNT, int)
    area = np.empty(COUNT, int)
    gear, brake = empty(128, 148), empty(444)
    g_text, g_dot = empty(135, 150), np.empty((COUNT, 2))
    for i, tile in enumerate(_frames(path, False)):
        mini = tile[3:363, 3:363]
        dots[i], red_counts[i] = read_marker(mini)
        labels[i] = has_no_fix_label(mini)
        white = cv2.inRange(mini, (143, 143, 143), (255, 255, 255))
        white[298:] = 0  # status strip below the course
        area[i] = enclosed_area(white, dots[i])
        support += white > 0
        packed[i] = np.packbits(white)
        counts[i] = cv2.countNonZero(white)
        readouts[i] = cv2.cvtColor(tile[:68, 364:914], cv2.COLOR_BGR2GRAY)
        lap[i] = cv2.cvtColor(tile[140:190, 364:694], cv2.COLOR_BGR2GRAY)
        green[i] = green_fill(tile[:444, 914:932])
        # Reorder red into the same channel as the green throttle detector.
        brake[i] = green_fill(tile[:444, 934:952][:, :, [0, 2, 1]])
        gear[i] = cv2.cvtColor(tile[:128, 960:1108], cv2.COLOR_BGR2GRAY)
        panel = tile[200:430, 364:812]
        g_text[i] = cv2.cvtColor(panel[:135, 20:170], cv2.COLOR_BGR2GRAY)
        g_dot[i] = g_marker(panel)
        tachometer[i] = tile[444:].mean(axis=(0, 2))
        scene[i] = cv2.cvtColor(tile[68:140, 364:556], cv2.COLOR_BGR2GRAY)
    track = support > COUNT * 0.55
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
