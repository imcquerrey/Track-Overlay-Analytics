"""The visible digits, fills, clock and camera must stand on their own."""

import unittest

import cv2
import numpy as np

from tests.overlay_audit.display import (
    accelerations,
    bars,
    dashboard,
    gear_number,
    read_lap,
)
from tests.overlay_audit.media import g_marker, green_fill
from tests.overlay_audit.results import Ledger
from tests.overlay_audit.verify import compare_scenes


def panel(rpm, mph, tps):
    pixels = np.zeros((68, 550), np.uint8)
    speed = f"{mph:.1f}"
    w = cv2.getTextSize(speed, 0, 1.425, 3)[0][0]
    for label, pos, scale in (
        (str(rpm), (7, 41), 1.425),
        (speed, (403 - w, 41), 1.425),
        (f"{tps}%", (454, 56), 1.05),
    ):
        cv2.putText(pixels, label, pos, 0, scale, 255, 3)
    return pixels


class DashboardTests(unittest.TestCase):
    def test_numbers_including_idle_zero_and_full_load(self):
        examples = [(930, 0.0, 0), (1234, 5.6, 78), (6789, 42.3, 100), (5801, 97.9, 2)]
        observations = dashboard(np.stack([panel(*row) for row in examples]))
        for i, name in enumerate(("rpm", "mph", "throttle")):
            np.testing.assert_allclose(observations[name][0], [row[i] for row in examples])

    def test_missing_speed_decimal_changes_the_reading(self):
        frame = panel(2966, 32.1, 3)
        frame[:48, 365:380] = 0
        self.assertTrue(np.isnan(dashboard(frame[None])["mph"][0][0]))

    def test_blank_readouts_do_not_decode_as_zero(self):
        images = np.zeros((2, 68, 550), np.uint8)
        images[1] = 255
        for values, _ in dashboard(images).values():
            self.assertTrue(np.isnan(values).all())

    def test_bars_agree_on_magnitude_and_orientation(self):
        green, white = np.zeros((3, 444), np.uint8), np.zeros((3, 1122), np.uint8)
        for i in range(3):
            green[i, 440 - 219 * i : 441] = 255
            white[i, : int(280.5 * (i + 1))] = 235
        # Add 5-pixel instrument tick marks.
        for pos in range(0, 1122, 140):
            white[:, pos : pos + 5] = 255 - white[:, pos : pos + 5]
        rpm, tps = bars(green, white)
        np.testing.assert_allclose(rpm, [2000, 4000, 6000], atol=50)
        np.testing.assert_allclose(tps, [0.0, 50.0, 100.0], atol=0.65)
        backwards_rpm, backwards_tps = bars(green[:, ::-1], white[:, ::-1])
        self.assertTrue(np.isnan(backwards_tps[1]))
        self.assertTrue(np.isnan(backwards_rpm).all())

    def test_same_green_channel_with_the_wrong_colors_is_rejected(self):
        pixels = np.full((444, 18, 3), 255, np.uint8)
        pixels[12:81] = (255, 255, 0)
        pixels[221:441] = (3, 228, 12)
        self.assertEqual(np.flatnonzero(green_fill(pixels) > 130).tolist(), list(range(221, 441)))

    def test_clock_must_advance(self):
        images = np.zeros((6, 50, 330), np.uint8)
        times = ["0:00.000", "0:00.033", "0:32.780", "1:02.738", "0:64.500"]
        for image, clock in zip(images, times):
            cv2.putText(image, "Lap  " + clock, (15, 45), 0, 1.116, 255, 4)
        seconds, _ = read_lap(images)
        np.testing.assert_allclose(seconds[:4], [0.0, 0.033, 32.780, 62.738])
        self.assertTrue(np.isnan(seconds[4:]).all())

    def test_gear_is_read_from_pixels(self):
        images = np.zeros((5, 128, 148), np.uint8)
        for i in range(4):
            cv2.putText(images[i], str(i), (35, 111), 0, 3.6, 255, 6)
        np.testing.assert_allclose(gear_number(images)[0], [0, 1, 2, 3, np.nan])

    def test_g_readings_preserve_sign_and_missing_is_distinct_from_erased(self):
        images = np.zeros((4, 135, 150), np.uint8)
        for i, text in enumerate(["Lat -0.89g", "Lat +1.21g", "Lat --.--g"]):
            cv2.putText(images[i], text, (9, 78), 0, 0.828, 210, 2)
        values, missing = accelerations(images)["lateral"]
        np.testing.assert_allclose(values, [-0.89, 1.21, np.nan, np.nan])
        np.testing.assert_array_equal(missing, [False, False, True, False])

    def test_compressed_gray_digits_on_dark_and_bright_backgrounds(self):
        values = np.array([-1.18, -1.10, -0.60, 0.35, 0.58, 0.98, 1.05, 1.08])
        samples = []
        for background in (25, 90):
            for value in values:
                image = np.full((135, 150), background, np.uint8)
                cv2.putText(image, f"Lat {value:+.2f}g", (9, 78), 0, 0.828, 210, 2)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])
                self.assertTrue(ok)
                samples.append(cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE))
        shown, missing = accelerations(np.stack(samples))["lateral"]
        self.assertFalse(missing.any())
        np.testing.assert_allclose(shown, np.tile(values, 2))

    def test_white_ball_is_independent_of_the_ring(self):
        image = np.zeros((230, 448, 3), np.uint8)
        cv2.circle(image, (318, 145), 77, (255, 255, 255), 4)
        self.assertTrue(np.isnan(g_marker(image)).all())
        cv2.circle(image, (291, 169), 15, (255, 255, 255), -1)
        np.testing.assert_allclose(g_marker(image), [-27, -24], atol=0.7)

    def test_five_frame_slip_in_a_low_contrast_scene(self):
        rng = np.random.default_rng(31)
        source = rng.integers(83, 89, size=(60, 72, 192), dtype=np.uint8)
        shifted = source.copy()
        shifted[25:40] = source[20:35]
        log = Ledger()
        compare_scenes(log, shifted, source)
        self.assertNotIn("camera.content", log.failures)
        self.assertIn("camera.timing", log.failures)
        np.testing.assert_array_equal(log.columns["camera_best_offset_frames"][25:40], -5)

    def test_one_frame_slip_and_freeze_visible_in_camera(self):
        source = np.random.default_rng(2).integers(15, 220, size=(24, 12, 32), dtype=np.uint8)
        log = Ledger()
        compare_scenes(log, source + 1, source)
        self.assertEqual(log.failures, [])
        changed = source.copy()
        changed[6:10] = source[5]
        changed[17] = source[18]
        log = Ledger()
        compare_scenes(log, changed, source)
        self.assertIn("camera.content", log.failures)
        self.assertIn("camera.repeated", log.failures)
        self.assertIn("camera.timing", log.failures)
        self.assertEqual(np.flatnonzero(log.columns["camera.content"]).tolist(), [6, 7, 8, 9, 17])
