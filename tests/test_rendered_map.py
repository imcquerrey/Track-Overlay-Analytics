"""Small deterministic drives exercise the actual renderer without an encoder."""

import unittest

import numpy as np

from tests.overlay_audit.media import has_no_fix_label, read_marker
from track_overlay.minimap import build_minimap


def drive(seconds, east, south=0, *, laps=1, phone=0, ecu=0, frames=None):
    """Project a synthetic drive near the equator. Positions in metres, speeds in m/s."""
    seconds = np.asarray(seconds, dtype=float)
    frames = seconds if frames is None else np.asarray(frames, dtype=float)

    def column(values):
        return np.broadcast_to(np.asarray(values, dtype=float), seconds.shape)

    sample = {
        "t_unix": seconds,
        "gps_lat": -column(south) / 111320,
        "gps_lon": column(east) / 111320,
        "lap_number": column(laps),
        "gps_speed_mps": column(phone),
    }
    return build_minimap(sample, frames, np.broadcast_to(ecu, frames.shape), 1.5)


def panel(minimap, index, anchor="topleft"):
    frame = np.full((700, 900, 3), 120, np.uint8)
    minimap.draw(frame, index, anchor)
    x = 900 - 387 if anchor.endswith("right") else 27
    y = 700 - 387 if anchor.startswith("bottom") else 27
    return frame[y : y + 360, x : x + 360]


class RenderedMapTests(unittest.TestCase):
    def test_slow_corner_makes_the_entire_loop_and_does_not_lose_the_tip(self):
        # Both the turn and the return approach are below 25 mph.
        t = np.arange(0, 21.1, 0.1)
        east = np.interp(t, [0, 1, 9, 11, 19, 21], [-8, 0, 64, 64, 0, 0])
        south = np.interp(t, [0, 1, 9, 11, 19, 21], [0, 0, 0, 16, 16, 0])
        m = drive(t, east, south, laps=np.where(t < 1, 4, np.where(t < 21, 5, 6)), phone=8, ecu=8)
        self.assertTrue(np.isfinite(m.markers).all())
        self.assertGreaterEqual(m.markers.min(), 14.99)
        self.assertLessEqual(m.markers.max(), 345.01)
        self.assertGreater(m.markers[110, 1] - m.markers[90, 1], 65)
        self.assertGreater(m.markers[90, 0] - m.markers[80, 0], 30)
        self.assertGreater(m.markers[110, 0] - m.markers[120, 0], 30)
        for i in [10, 85, 90, 100, 110, 165, 210]:
            x, y = np.rint(m.markers[i]).astype(int)
            self.assertGreater(int(m.background[y, x, 0]), 200)
        # The approach is in frame but is not painted into the flying lap.
        x, y = np.rint(m.markers[0]).astype(int)
        self.assertLess(int(m.background[y, x, 0]), 50)

    def test_first_timed_lap_does_not_draw_the_approach_as_part_of_the_track(self):
        t = np.arange(0, 21.1, 0.1)
        east = np.interp(t, [0, 1, 9, 11, 19, 21], [-8, 0, 64, 64, 0, 0])
        south = np.interp(t, [0, 1, 9, 11, 19, 21], [0, 0, 0, 16, 16, 0])
        laps = np.where(t < 1, np.nan, np.where(t < 21, 1, 2))
        view = drive(t, east, south, laps=laps, phone=8, ecu=8)
        self.assertTrue(np.isfinite(view.markers).all())
        x, y = np.rint(view.markers[0]).astype(int)
        self.assertLess(int(view.background[y, x, 0]), 50)
        x, y = np.rint(view.markers[90]).astype(int)
        self.assertGreater(int(view.background[y, x, 0]), 200)

    def test_true_stop_then_wheel_motion_on_stale_fix_then_recovery(self):
        t = np.arange(51) / 10
        m = drive(t, np.maximum(0, t - 3) * 10, ecu=np.where(t < 1, 0, 10))
        for i, available in [(0, True), (6, True), (16, False), (26, False), (36, True), (48, True)]:
            view = panel(m, i)
            self.assertEqual(read_marker(view)[1], int(available))
            self.assertEqual(bool(has_no_fix_label(view)), not available)
        self.assertGreater(m.markers[48, 0], m.markers[36, 0])

    def test_receiver_alone_can_disprove_a_stop(self):
        m = drive([0, 0.1, 0.2], 0, ecu=0, phone=5)
        self.assertTrue(np.isnan(m.markers).all())
        self.assertTrue(has_no_fix_label(panel(m, 1)))

    def test_low_speed_crawl_in_either_direction(self):
        t = np.arange(31) / 10
        for speed in (0.8, -0.8):
            m = drive(t, speed * t, phone=abs(speed), ecu=speed)
            self.assertTrue((np.diff(m.markers[:, 0]) * speed > 0).all())

    def test_visible_slow_movement_between_whole_pixels(self):
        # The marker travels only 0.26 px per frame at this scale. With an
        # integer-only center, four consecutive views can share one position.
        t = np.arange(20) / 20
        m = drive(t, t * 0.8, phone=0.8, ecu=0.8)
        centers = np.array([read_marker(panel(m, i))[0] for i in range(len(t))])
        self.assertTrue(np.isfinite(centers).all())
        self.assertLess(np.max(abs(centers[:, 0] - m.markers[:, 0])), 0.25)
        self.assertTrue((np.diff(centers[:, 0]) > 0).all())

    def test_reversal_does_not_get_flattened_by_a_progress_filter(self):
        t = np.arange(41) / 20
        east = 8 * (1 - abs(t - 1))
        m = drive(t, east, ecu=8, phone=8)
        self.assertTrue((np.diff(m.markers[:21, 0]) > 0).all())
        self.assertTrue((np.diff(m.markers[20:, 0]) < 0).all())
        np.testing.assert_allclose(m.markers[0], m.markers[-1])

    def test_calculated_rows_between_receiver_samples_are_not_position_losses(self):
        t = np.arange(41) / 10
        live = (np.arange(41) % 5 == 0) & ((t <= 1) | (t >= 3))
        m = drive(t, np.where(live, 9 * t, np.nan), south=np.where(live, 0, np.nan),
                  phone=np.where(live, 9, np.nan), ecu=9)
        self.assertTrue(np.isfinite(m.markers[:11]).all())
        self.assertTrue(np.all(np.diff(m.markers[:11, 0]) > 0))
        self.assertTrue(np.isnan(m.markers[11:30]).all())
        self.assertTrue(np.isfinite(m.markers[30:]).all())

    def test_discontinuous_fixes_do_not_draw_a_shortcut(self):
        m = drive([0, 1, 4, 5], [0, 10, 70, 80], frames=np.arange(11) / 2)
        self.assertTrue(np.isnan(m.markers[3:8]).all())
        self.assertTrue(np.isfinite(m.markers[[2, 8]]).all())
        self.assertLess(int(m.background[180, 180, 0]), 60)
        self.assertTrue(has_no_fix_label(panel(m, 5)))

    def test_invalid_receiver_point_does_not_rescale_the_track(self):
        for outlier in [np.nan, 8000, 111320 * 220]:
            m = drive([0, 0.1, 0.2, 0.3, 0.4], [0, 1, outlier, 3, 4])
            self.assertTrue(np.isnan(m.markers[2]).all())
            self.assertGreater(m.markers[4, 0] - m.markers[0, 0], 24)

    def test_no_extrapolation_before_or_after_the_log(self):
        m = drive([1, 2], [0, 20], frames=[0, 1, 1.25, 2, 3])
        self.assertTrue(np.isnan(m.markers[[0, 4]]).all())
        np.testing.assert_allclose(m.markers[2], 0.75 * m.markers[1] + 0.25 * m.markers[3])

    def test_missing_data_and_a_lone_point_display_an_explicit_status(self):
        for seconds in [[], [1], [0, 1, 2]]:
            m = drive(seconds, np.nan if len(seconds) > 1 else 0, frames=[1])
            self.assertTrue(has_no_fix_label(panel(m, 0)))
            self.assertEqual(read_marker(panel(m, 0))[1], 0)

    def test_out_of_order_and_duplicate_fixes_use_last_recorded_value(self):
        m = drive([1, 0, 1, 2], [999, 0, 10, 20], frames=[0, 1, 2])
        self.assertTrue(np.isfinite(m.markers).all())
        np.testing.assert_allclose(m.markers[1], (m.markers[0] + m.markers[2]) / 2)

    def test_all_four_screen_corners_keep_the_same_marker_position(self):
        m = drive([0, 1], [0, 16], [25, 0])
        for anchor in ["topleft", "topright", "bottomleft", "bottomright"]:
            for i in [0, 1]:
                position, count = read_marker(panel(m, i, anchor))
                self.assertEqual(count, 1)
                np.testing.assert_allclose(position, m.markers[i], atol=0.6)
