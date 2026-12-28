"""Read the default 4K HUD from decoded pixels, without consulting the logs."""

import itertools

import cv2
import numpy as np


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
        glare = np.maximum(0, np.median(images[:, :10], axis=(1, 2)) - 32).astype(np.float32)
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
            if ink.sum() < 4:
                raise ValueError(f"Missing punctuation in template {pattern}")
            support = white[:, :, left:stop][:, ink].mean(1)
            score[support < 0.60] = 1.0
        use = score < best
        best[use] = score[use]
        out[use] = value[use]
    out[best > 0.19] = np.nan
    return out, best


def dashboard(images):
    """Numbers are extracted before the ECU reference is compared."""
    return {
        "rpm": _read(images[:, :48, :125], (7, 41), 0.95 * 1.5, ("###", "####")),
        "mph": _read(
            images[:, :48, 290:413], (113, 41), 0.95 * 1.5, ("#.#", "##.#"), right=True, divisor=10
        ),
        "throttle": _read(images[:, 30:65, 447:546], (7, 26), 0.70 * 1.5, ("#%", "##%", "###%")),
    }


def read_lap(images):
    """Read the minute, second and millisecond digits without a clock prediction."""
    raw, residual = _read(
        images[:, :, :248], (15, 45), 0.62 * 1.5 * 1.2, ("Lap  #:##.###",), thickness=4
    )
    valid = raw % 100000 < 60000
    seconds = (raw // 100000) * 60 + (raw % 100000) / 1000
    return np.where(valid, seconds, np.nan), residual


def gear_number(images):
    return _read(images, (35, 111), 3.6, ("#",), thickness=6)


def accelerations(images):
    # The first 396 frames of the source lack lateral G. Distinguish the
    # displayed unavailable string from erased text or an invented zero.
    result = {}
    settings = [
        ("total", 0, 31, 1.116, 4, ("#.##g",), "--.--g"),
        ("lateral", 48, 30, 0.828, 2, ("Lat +#.##g", "Lat -#.##g"), "Lat --.--g"),
        ("longitudinal", 95, 30, 0.828, 2, ("Lon +#.##g", "Lon -#.##g"), "Lon --.--g"),
    ]
    for name, top, y, size, thickness, formats, missing in settings:
        crops = images[:, top : top + 40]
        ink = 255 if name == "total" else 210
        values, _ = _read(crops, (9, y), size, formats, thickness=thickness, divisor=100, ink_level=ink)
        glyph = np.zeros(crops.shape[1:], np.uint8)
        cv2.putText(glyph, missing, (9, y), 0, size, 255, thickness)
        errors = np.count_nonzero((crops > round(160 * ink / 255)) != (glyph > 160), axis=(1, 2))
        result[name] = values, errors < 0.24 * np.count_nonzero(glyph)
    return result


def vertical_bar(signal):
    """Read a colored vertical bar, allowing for its one-pixel baseline."""
    lit = signal > 130
    heights = lit.sum(axis=1)
    percent = np.maximum(0, heights - 1) * (100 / 438)
    rows = np.arange(lit.shape[1])
    expected = (rows <= 440) & (rows > 440 - heights[:, None])
    percent[np.count_nonzero(lit != expected, axis=1) > 4] = np.nan
    return percent


def bars(green, white):
    """Recover fill lengths in visible units, ignoring the RPM scale tick marks."""
    # The major scale ticks are five pixels wide. Use an 11-pixel horizontal
    # majority to remove them without smoothing across different frames.
    fill = (white > 150).astype(np.int16)
    fill[:, :4], fill[:, -4:] = 1, 0
    sums = np.pad(fill, ((0, 0), (6, 5)), mode="edge").cumsum(1)
    solid = (sums[:, 11:] - sums[:, :-11]) > 5
    widths = solid.sum(axis=1)
    rpm = widths * (8000 / 1122)
    expected = np.arange(solid.shape[1]) < widths[:, None]
    rpm[np.count_nonzero(solid != expected, axis=1) > 10] = np.nan
    return rpm, vertical_bar(green)
