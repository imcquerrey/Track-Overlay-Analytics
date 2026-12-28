"""Read the default HUD from decoded pixels, without consulting the logs."""

import itertools

import cv2
import numpy as np

from .layout import LAYOUTS


def _width(text, size, thickness):
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)[0][0]


def _read(images, origin, size, formats, right=False, thickness=3, divisor=1, ink_level=255):
    """Score each digit, then reject text if the complete pattern is a poor fit.

    OpenCV's Hershey font is fixed-pitch for digits. Render just ten example
    strings per format. Character comparisons include punctuation and padding.
    """
    n, h, w = images.shape
    white = (images > round(160 * ink_level / 255)).astype(np.float32)
    if ink_level < 255:
        # The smaller gray text is susceptible to codec damage. Preserve the
        # shades at glyph edges and compensate for road glare above the normal
        # dark panel (32 gray levels). The top margin contains no text.
        glare = np.maximum(0, np.median(images[:, : min(10, h // 4)], axis=(1, 2)) - 32).astype(np.float32)
        shades = (images.astype(np.float32) - glare[:, None, None]) / np.maximum(
            1, ink_level - glare[:, None, None]
        )
    total = white.sum((1, 2))
    best = np.full(n, np.inf)
    out = np.full(n, np.nan)
    for pattern in formats:
        order = [i for i, char in enumerate(pattern) if char == "#"]
        text = pattern.replace("#", "0")
        start = origin[0] - (_width(text, size, thickness) if right else 0)
        templates = np.zeros((10, h, w), np.uint8)
        for i, img in enumerate(templates):
            cv2.putText(
                img,
                pattern.replace("#", str(i)),
                (start, origin[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                size,
                255,
                thickness,
                cv2.LINE_8,
            )
        cut = [0] + [start + _width(text[:i], size, thickness) - 1 for i in order[1:]] + [w]
        errors = np.zeros(n)
        value = np.zeros(n)
        for left, right_edge in itertools.pairwise(cut):
            part = white[:, :, left:right_edge].reshape(n, -1)
            glyphs = (templates[:, :, left:right_edge] > 160).reshape(10, -1).astype(np.float32)
            # The mismatching pixel count between two binary images.
            delta = part.sum(1)[:, None] + glyphs.sum(1) - 2 * (part @ glyphs.T)
            if ink_level < 255:
                signal = shades[:, :, left:right_edge].reshape(n, -1)
                shapes = templates[:, :, left:right_edge].reshape(10, -1).astype(np.float32) / 255
                # The common image-energy term cancels when comparing candidates.
                chosen = ((shapes * shapes).sum(1) - 2 * signal @ shapes.T).argmin(1)
            else:
                chosen = delta.argmin(1)
            value = 10 * value + chosen
            errors += delta[np.arange(n), chosen]
        value /= divisor
        if "-" in pattern:
            value = -value
        score = errors / np.maximum(total, 1)
        # A missing decimal changes 32.1 to 321 while barely affecting the
        # whole-text residual. Require punctuation to be legible on its own.
        for col, token in enumerate(pattern):
            if token not in ".:%":
                continue
            left = start + _width(text[:col], size, thickness) - thickness
            stop = start + _width(text[: col + 1], size, thickness) - thickness
            # Keep only ink shared by all ten neighboring digits.
            ink = np.all(templates[:, :, left:stop] > 160, axis=0)
            # A 720p G-force decimal is a single native pixel.
            if ink.sum() < (1 if size < 0.5 else 4):
                raise ValueError(f"Missing punctuation in template {pattern}")
            support = white[:, :, left:stop][:, ink].mean(1)
            score[support < 0.60] = 1.0
        use = score < best
        best[use] = score[use]
        out[use] = value[use]
    out[best > 0.19] = np.nan
    return out, best


def dashboard(images, height=2160):
    """Read independently measured windows and baselines within the numbers crop."""
    scale = LAYOUTS[height].scale
    weight = round(2 * scale)
    # Each entry contains x/y limits and the local glyph baseline.
    rpm, mph, tps = {
        2160: ((0, 0, 125, 48, 7, 41), (290, 0, 413, 48, 113, 41), (447, 30, 546, 65, 7, 26)),
        1080: ((0, 0, 88, 32, 4, 27), (194, 0, 276, 32, 74, 27), (296, 20, 362, 44, 6, 17)),
        720: ((0, 0, 64, 24, 4, 20), (146, 0, 208, 24, 56, 20), (224, 11, 274, 32, 4, 15)),
    }[height]

    def number(region, size, formats, **kwargs):
        l, t, r, b, x, y = region
        return _read(
            images[:, t:b, l:r], (x, y), size * scale, formats, thickness=weight, **kwargs
        )

    return {
        "rpm": number(rpm, 0.95, ("###", "####")),
        "mph": number(mph, 0.95, ("#.#", "##.#"), right=True, divisor=10),
        "throttle": number(tps, 0.70, ("#%", "##%", "###%")),
    }


def read_lap(images, height=2160):
    """Read the minute, second and millisecond digits without a clock prediction."""
    scale = LAYOUTS[height].scale
    origin, width = {2160: ((15, 45), 248), 1080: ((9, 31), 166), 720: ((7, 23), 124)}[height]
    raw, residual = _read(
        images[:, :, :width], origin, 0.62 * scale * 1.2, ("Lap  #:##.###",),
        thickness=round(2 * scale * 1.2),
    )
    valid = raw % 100000 < 60000
    seconds = (raw // 100000) * 60 + (raw % 100000) / 1000
    return np.where(valid, seconds, np.nan), residual


def gear_number(images, height=2160):
    scale = LAYOUTS[height].scale
    origin = {2160: (35, 111), 1080: (23, 74), 720: (18, 56)}[height]
    return _read(images, origin, 2.4 * scale, ("#",), thickness=round(4 * scale))


def accelerations(images, height=2160):
    # Distinguish an explicit unavailable string from erased text or an invented zero.
    scale = LAYOUTS[height].scale * 1.2
    x, rows, baselines, span = {
        2160: (9, (0, 48, 95), (31, 30, 30), 40),
        1080: (7, (0, 31, 62), (21, 21, 21), 28),
        720: (4, (0, 23, 46), (15, 15, 15), 22),
    }[height]
    result = {}
    settings = [
        ("total", 0.62 * scale, round(2 * scale), ("#.##g",), "--.--g"),
        ("lateral", 0.46 * scale, round(scale), ("Lat +#.##g", "Lat -#.##g"), "Lat --.--g"),
        ("longitudinal", 0.46 * scale, round(scale), ("Lon +#.##g", "Lon -#.##g"), "Lon --.--g"),
    ]
    for top, y, (name, size, thickness, formats, missing) in zip(rows, baselines, settings):
        crops = images[:, top : top + span]
        ink = 255 if name == "total" else 210
        values, _ = _read(crops, (x, y), size, formats, thickness=thickness, divisor=100, ink_level=ink)
        glyph = np.zeros(crops.shape[1:], np.uint8)
        cv2.putText(glyph, missing, (x, y), 0, size, 255, thickness)
        errors = np.count_nonzero((crops > round(160 * ink / 255)) != (glyph > 160), axis=(1, 2))
        result[name] = values, errors < 0.24 * np.count_nonzero(glyph)
    return result


def vertical_bar(signal):
    """Read a colored vertical bar, allowing for its one-pixel baseline."""
    lit = signal > 130
    heights = lit.sum(axis=1)
    full = {444: 438, 298: 292, 224: 219}[signal.shape[1]]
    percent = np.maximum(0, heights - 1) * (100 / full)
    rows = np.arange(lit.shape[1])
    bottom = lit.shape[1] - 4
    expected = (rows <= bottom) & (rows > bottom - heights[:, None])
    percent[np.count_nonzero(lit != expected, axis=1) > 4] = np.nan
    return percent


def bars(green, white):
    """Recover fill lengths in visible units, ignoring the RPM scale tick marks."""
    # A horizontal majority just wider than twice the thickest tick removes
    # scale markings without smoothing across different frames.
    tick = 5 if white.shape[1] == 1122 else 3
    window = 2 * tick + 1
    fill = (white > 150).astype(np.int16)
    fill[:, :4], fill[:, -4:] = 1, 0
    sums = np.pad(fill, ((0, 0), (tick + 1, tick)), mode="edge").cumsum(1)
    solid = (sums[:, window:] - sums[:, :-window]) > tick
    widths = solid.sum(axis=1)
    # A lit endpoint represents the entire last pixel interval. Its midpoint
    # matters at HD (14.3 RPM per pixel at 720p). Retain the original 4K fit.
    endpoint = 0 if white.shape[1] == 1122 else 0.5
    rpm = (widths - endpoint) * (8000 / white.shape[1])
    expected = np.arange(solid.shape[1]) < widths[:, None]
    rpm[np.count_nonzero(solid != expected, axis=1) > 2 * tick] = np.nan
    return rpm, vertical_bar(green)
