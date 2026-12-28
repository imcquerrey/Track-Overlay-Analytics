"""Independent HD controls for the finished-MP4 reader."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from tests.overlay_audit import media
from tests.overlay_audit.display import accelerations, bars, dashboard, read_lap
from tests.overlay_audit.layout import LAYOUTS


class HDReaderTests(unittest.TestCase):
    def test_one_desaturated_edge_scanline_requires_adjacent_color(self):
        for red, luma in [(True, 76), (False, 150)]:
            strip = np.full((224, 8, 3), 12, np.uint8)
            strip[10] = strip[207] = strip[206] = luma
            strip[208:221] = (0, 249, 0)
            signal = media.green_fill(strip, red_bar=red)
            np.testing.assert_array_equal(np.flatnonzero(signal > 130), np.arange(207, 221))

    def test_explicit_output_size_rejects_a_different_supported_profile(self):
        original = Path(__file__).resolve().parents[1] / "GX010055.mp4"
        with self.assertRaisesRegex(ValueError, "Expected 1080p. Found 2160p"):
            media.probe(original, expected_height=1080)

    def test_native_crops_fit_without_overlap_in_the_decode_pipe(self):
        for height, layout in LAYOUTS.items():
            with self.subTest(height=height):
                _, shape, crops = media._tiles(layout)
                used = np.zeros(shape, np.uint8)
                for name, slices in crops.items():
                    box = getattr(layout, name)
                    self.assertTrue(all(value % 2 == 0 for value in box))
                    self.assertLessEqual(box.x + box.w, height * 16 // 9)
                    self.assertLessEqual(box.y + box.h, height)
                    expected = (72, 192) if name == "road" else (box.h, box.w)
                    self.assertEqual(used[slices].shape, expected)
                    used[slices] += 1
                self.assertEqual(used.max(), 1)

    def test_speed_decimal_and_clock_at_native_size(self):
        for height, size, right, baseline, decimal, timer, font in [
            (1080, 0.95, 268, 27, slice(243, 249), (9, 31), 0.744),
            (720, 0.7125, 202, 20, slice(184, 188), (7, 23), 0.558),
        ]:
            with self.subTest(height=height):
                box = LAYOUTS[height].readouts
                samples = np.zeros((3, box.h, box.w), np.uint8)
                width = cv2.getTextSize("32.1", 0, size, 2)[0][0]
                cv2.putText(samples[0], "32.1", (right - width, baseline), 0, size, 255, 2)
                samples[1] = samples[0]
                samples[1, :, decimal] = 0
                values, _ = dashboard(samples, height)["mph"]
                np.testing.assert_allclose(values, [32.1, np.nan, np.nan])
                box = LAYOUTS[height].lap
                clocks = np.zeros((3, box.h, box.w), np.uint8)
                for image, time in zip(clocks, ["0:00.033", "1:02.738"]):
                    cv2.putText(image, "Lap  " + time, timer, 0, font, 255, 2)
                np.testing.assert_allclose(read_lap(clocks, height)[0], [0.033, 62.738, np.nan])

    def test_thin_gray_glyphs_require_a_real_value_or_an_explicit_placeholder(self):
        for height, origin, size in [(1080, (7, 52), 0.552), (720, (4, 38), 0.414)]:
            with self.subTest(height=height):
                box = LAYOUTS[height].g_text
                samples = np.full((4, box.h, box.w), 36, np.uint8)
                for image, text in zip(samples, ["Lat -0.82g", "Lat +1.21g", "Lat --.--g"]):
                    cv2.putText(image, text, origin, 0, size, 210, 1)
                values, missing = accelerations(samples, height)["lateral"]
                np.testing.assert_allclose(values, [-0.82, 1.21, np.nan, np.nan])
                np.testing.assert_array_equal(missing, [False, False, True, False])

    def test_fill_lengths_under_three_pixel_tick_marks(self):
        for width, height, full in [(748, 298, 292), (560, 224, 219)]:
            with self.subTest(width=width):
                rpm = np.arange(900, 1100)
                white = np.zeros((len(rpm), width), np.uint8)
                edge = (rpm * width // 8000)[:, None]
                white[np.arange(width) <= edge] = 235
                tick = width // 8
                white[:, tick - 1 : tick + 2] = np.where(edge > tick, 0, 255)
                pedal = np.zeros((len(rpm), height), np.uint8)
                pedal[:, height - 4 - full // 2 : height - 3] = 255
                observed, pct = bars(pedal, white)
                np.testing.assert_allclose(observed, rpm, atol=50)
                np.testing.assert_allclose(pct, 50, atol=0.65)
                self.assertTrue(np.isnan(bars(pedal[:, ::-1], white)[1]).all())

    def test_native_marker_and_status_are_distinct(self):
        for side, radius, font in [(240, 4, 0.61), (180, 3, 0.4575)]:
            with self.subTest(side=side):
                image = np.zeros((side, side, 3), np.uint8)
                self.assertFalse(media.has_no_fix_label(image))
                cv2.putText(image, "GPS UNAVAILABLE", (25, side - 15), 0, font,
                            (54, 192, 255), 1, cv2.LINE_AA)
                self.assertTrue(media.has_no_fix_label(image))
                self.assertEqual(media.read_marker(image)[1], 0)
                cv2.circle(image, (44, 50), radius, (0, 0, 255), -1, cv2.LINE_AA)
                np.testing.assert_allclose(media.read_marker(image)[0], (44, 50), atol=0.3)
                cv2.circle(image, (94, 60), radius, (0, 0, 255), -1, cv2.LINE_AA)
                position, count = media.read_marker(image)
                self.assertEqual(count, 2)
                self.assertTrue(np.isnan(position).all())
