"""Positive and negative controls. None of these depend on private renderer state."""

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from tests.overlay_audit.media import (
    course_overlap,
    enclosed_area,
    has_no_fix_label,
    read_marker,
)
from tests.overlay_audit.motion import check_map, motion_checks
from tests.overlay_audit.reference import COUNT, FPS, LEGACY_RC_ZERO, TIMES, gps_conflict, reference
from tests.overlay_audit.results import Ledger


class MarkerTests(unittest.TestCase):
    def test_one_dot_only(self):
        im = np.zeros((360, 360, 3), np.uint8)
        self.assertEqual(read_marker(im)[1], 0)
        cv2.circle(im, (80, 93), 6, (0, 0, 255), -1, cv2.LINE_AA)
        xy, count = read_marker(im)
        self.assertEqual(count, 1)
        np.testing.assert_allclose(xy, [80, 93], atol=0.2)
        cv2.circle(im, (145, 133), 6, (0, 0, 255), -1, cv2.LINE_AA)
        xy, count = read_marker(im)
        self.assertEqual(count, 2)
        self.assertTrue(np.isnan(xy).all())

    def test_label_cannot_cover_up_spurious_red_markers(self):
        im = np.zeros((360, 360, 3), np.uint8)
        self.assertFalse(has_no_fix_label(im))
        cv2.putText(im, "GPS UNAVAILABLE", (45, 336), 0, 0.92, (54, 192, 255), 2, cv2.LINE_AA)
        self.assertTrue(has_no_fix_label(im))
        for x in [120, 180]:
            cv2.circle(im, (x, 100), 6, (0, 0, 255), -1)
        self.assertEqual(read_marker(im)[1], 2)

    def test_white_pixel_count_alone_is_not_a_map(self):
        course = np.zeros((360, 360), np.uint8)
        cv2.circle(course, (180, 180), 112, 1, 8)
        square = np.zeros_like(course)
        square[100:180, 100:180] = 1
        overlap = course_overlap(np.stack([np.packbits(m) for m in (course, square)]), course)
        self.assertEqual(overlap[0], 1.0)
        self.assertLess(overlap[1], 0.05)


class DrivingTests(unittest.TestCase):
    def evaluate(self, path, dots):
        log = Ledger()
        motion_checks(log, dots, path, path, np.ones(len(path), bool))
        return log.failures

    def test_real_stop_then_launch(self):
        x = np.r_[np.ones(45) * 10, np.linspace(10, 60, 120)]
        path = np.column_stack((x, np.ones_like(x) * 5))
        self.assertEqual(self.evaluate(path, np.rint(path)), [])
        freeze = np.rint(path)
        freeze[67:103] = freeze[67]
        self.assertIn("map.motion", self.evaluate(path, freeze))

    def test_a_real_spin_or_reversal_is_allowed_but_cannot_mask_a_stuck_dot(self):
        phi = np.linspace(0.0, 2 * np.pi, 90)
        for path in (
            np.c_[4 * np.sin(phi), 4 * np.cos(phi)],
            np.c_[np.abs(np.arange(90) - 45) * 0.45, np.zeros(90)],
        ):
            self.assertEqual(self.evaluate(path, np.rint(path)), [])
            self.assertIn("map.motion", self.evaluate(path, np.zeros_like(path)))
        circle = np.c_[4 * np.sin(phi), 4 * np.cos(phi)]
        self.assertIn("map.direction", self.evaluate(circle, circle[::-1]))

    def test_stale_coordinates_even_if_phone_speed_is_nonzero(self):
        fixed = np.zeros((90, 2))
        self.assertTrue(gps_conflict(np.full(90, 30.0), np.full(90, 13.0), fixed).all())
        self.assertFalse(gps_conflict(np.zeros(90), np.zeros(90), fixed).any())

    def test_slow_crawl_with_rounded_pixels(self):
        n = 180
        path = np.c_[np.arange(n) * 0.8 / FPS, np.zeros(n)]
        self.assertFalse(gps_conflict(np.full(n, 0.8 / 0.44704), np.full(n, 0.8), path).any())
        self.assertEqual(self.evaluate(path, np.rint(path)), [])
        self.assertIn("map.motion", self.evaluate(path, np.ones_like(path)))
        jitter = 0.5 + np.random.default_rng(666).uniform(-0.12, 0.12, path.shape)
        self.assertIn("map.motion", self.evaluate(path, jitter))


class FullLapControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the original stale-fix interval even after correcting the pairing.
        cls.ref = reference(Path(__file__).resolve().parents[1], phone=LEGACY_RC_ZERO)
        course = cls.ref.course
        offset = 0.5 * (course.min(0) + course.max(0))
        cls.scale = 330 / np.max(np.ptp(course, axis=0))
        cls.path = 180 + (cls.ref.gps_xy - offset) * cls.scale
        white = np.zeros((360, 360), np.uint8)
        pts = np.round(180 + (course - offset) * cls.scale).astype(np.int32)
        cv2.polylines(white, [pts], True, 1, 3)
        cls.track = white.astype(bool)

    def setUp(self):
        self.dot = np.round(self.path)
        self.dot[self.ref.unavailable] = np.nan
        self.frames = SimpleNamespace(
            dots=self.dot,
            line_count=np.full(COUNT, self.track.sum()),
            track=self.track,
            line_overlap=np.ones(COUNT),
            marker_count=(~self.ref.unavailable).astype(int),
            unavailable_label=self.ref.unavailable.copy(),
            loop_area=np.full(COUNT, enclosed_area(self.track, self.dot[-1])),
        )

    def failures(self):
        audit = Ledger()
        check_map(audit, self.frames, self.ref)
        return audit.failures

    def test_accurate_drive_including_pit_warning_passes(self):
        self.assertEqual(self.failures(), [])

    def test_corner_plateau_with_codec_jitter(self):
        mask = (TIMES >= 78) & (TIMES < 79)
        self.dot[mask] = self.dot[mask][0] + np.random.default_rng(5).uniform(
            -0.15, 0.15, (mask.sum(), 2)
        )
        self.assertIn("map.motion", self.failures())

    def test_smooth_lag_through_corner(self):
        idx = np.arange(COUNT)
        lag = 12 * np.clip(np.minimum(TIMES - 77.5, 82 - TIMES), 0, 1)
        moved = np.column_stack([np.interp(idx - lag, idx, axis) for axis in self.path.T])
        self.dot[lag > 0] = np.round(moved[lag > 0])
        self.assertIn("map.timing", self.failures())

    def test_false_spin_during_standstill(self):
        phi = np.linspace(0, 2 * np.pi, 31)
        self.dot[:31] += np.rint(2 * self.scale * np.c_[np.cos(phi), np.sin(phi)])
        self.assertIn("map.stopped", self.failures())

    def test_teleport_away_and_back(self):
        self.dot[990] += [35, 20]
        failures = self.failures()
        for name in ("map.position", "map.jumps"):
            self.assertIn(name, failures)

    def test_clipping_a_hairpin_to_the_border_is_detected(self):
        xy = self.ref.gps_xy.copy()
        xy[2355:2375, 0] += 40
        self.ref = replace(self.ref, gps_xy=xy)
        self.dot[2355:2375, 0] = 359
        self.assertIn("map.bounds", self.failures())

    def test_missing_marker_is_not_a_stop(self):
        self.dot[1234:1250] = np.nan
        self.assertIn("map.visibility", self.failures())

    def test_unavailable_indicator_does_not_exempt_duplicate_dots(self):
        self.frames.marker_count[100] = 2
        self.assertIn("map.stale_fix", self.failures())

    def test_unlabelled_gap(self):
        self.frames.unavailable_label[100] = False
        self.assertIn("map.stale_fix", self.failures())

    def test_a_short_break_in_the_white_course_is_detected(self):
        track = self.track.copy()
        track[65:113, 198:325] = False
        self.frames.loop_area[800] = enclosed_area(track, self.dot[800])
        self.assertIn("map.closed_loop", self.failures())

    def test_swapped_map_with_same_amount_of_white(self):
        self.frames.line_overlap[1800] = 0.01
        self.assertIn("map.track", self.failures())
