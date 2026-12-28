"""Measured screen rectangles for the three default Grange exports.

These are independent of the renderer. In particular, HD text and panel
positions are not a linear reduction of the 4K image.
"""

from dataclasses import dataclass
from typing import NamedTuple


class Box(NamedTuple):
    x: int
    y: int
    w: int
    h: int

    def crop(self):
        return f"crop={self.w}:{self.h}:{self.x}:{self.y}"


@dataclass(frozen=True)
class Layout:
    scale: float
    road: Box
    minimap: Box
    readouts: Box
    green: Box
    brake: Box
    tachometer: Box
    gear: Box
    lap: Box
    g_panel: Box
    ring: tuple[int, int, int]  # center and radius within g_panel
    g_text: Box  # within g_panel


# FFmpeg crops start on even chroma coordinates. For the odd-aligned 4K
# minimap and 720p tachometer, discard the extra edge pixels after decoding.
LAYOUTS = {
    2160: Layout(
        scale=1.5,
        road=Box(960, 780, 1920, 720),
        minimap=Box(24, 24, 364, 364),
        readouts=Box(3032, 1730, 550, 68),
        green=Box(3780, 1684, 18, 444),
        brake=Box(2676, 1684, 18, 444),
        tachometer=Box(2676, 1596, 1122, 10),
        gear=Box(3168, 1856, 148, 128),
        lap=Box(36, 1826, 330, 50),
        g_panel=Box(688, 1840, 448, 230),
        ring=(318, 145, 77),
        g_text=Box(20, 0, 150, 135),
    ),
    1080: Layout(
        scale=1.0,
        road=Box(60, 420, 960, 360),
        minimap=Box(18, 18, 240, 240),
        readouts=Box(1382, 794, 368, 46),
        green=Box(1880, 762, 12, 298),
        brake=Box(1144, 762, 12, 298),
        tachometer=Box(1144, 704, 748, 8),
        gear=Box(1472, 878, 96, 82),
        lap=Box(24, 858, 220, 36),
        g_panel=Box(460, 868, 300, 156),
        ring=(210, 96, 51),
        g_text=Box(10, 0, 100, 90),
    ),
    720: Layout(
        scale=0.75,
        road=Box(40, 280, 640, 240),
        minimap=Box(14, 14, 180, 180),
        readouts=Box(876, 506, 276, 34),
        green=Box(1250, 482, 8, 224),
        brake=Box(700, 482, 8, 224),
        tachometer=Box(698, 438, 562, 6),
        gear=Box(944, 568, 74, 64),
        lap=Box(18, 556, 166, 28),
        g_panel=Box(344, 564, 226, 116),
        ring=(159, 70, 39),
        g_text=Box(10, 0, 78, 68),
    ),
}
