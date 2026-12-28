"""Sanity checks for the repository's public inputs and known drive."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.overlay_audit.reference import FPS, LEGACY_RC_ZERO, TIMES, check_inputs, reference
from tests.overlay_audit.results import runs
from track_overlay.data_marks import load_data_marks
from track_overlay.video_io import can_encode_frame, probe_video_props

ROOT = Path(__file__).resolve().parents[1]


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference(ROOT)

    def test_both_sample_names_still_refer_to_the_same_files(self):
        check_inputs(ROOT, "GX010056")

    def test_camera_metadata(self):
        meta = probe_video_props(str(ROOT / "GX010055.mp4"))
        self.assertIsNotNone(meta)
        self.assertEqual((meta["W"], meta["H"]), (3840, 2160))
        self.assertAlmostEqual(meta["fps_avg"], FPS, places=6)

    def test_pairings_and_marks(self):
        names = ["GX010055", "GX010056"]
        marks = load_data_marks(str(ROOT / "dataMarks.txt"), names)
        self.assertEqual(set(marks), set(names))
        self.assertEqual(marks[names[0]], marks[names[1]])
        self.assertEqual(
            marks[names[0]],
            {
                "VIDEO_TRIM_START_S": "0:00",
                "VIDEO_TRIM_END_S": "1:40",
                "VIDEO_SYNC_AT_MMSS": "0:20.400",
                "LOG_SYNC_AT_MMSS": "4:04.560",
                "SYNC_FINE_TUNE_MS": 900,
            },
        )

    def test_sample_has_one_full_flying_lap(self):
        np.testing.assert_allclose(self.ref.laps, [20.280, 87.113], atol=0.001)
        self.assertGreater(np.corrcoef(self.ref.gps_mps, self.ref.mph)[0, 1], 0.99)

    def test_pit_exit_is_corroborated_by_both_logs(self):
        self.assertFalse(self.ref.unavailable.any())
        path = self.ref.gps_xy[TIMES <= 10]
        ground = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        wheel = self.ref.mph[TIMES <= 10].sum() * 0.44704 / FPS
        self.assertAlmostEqual(ground, 32, delta=1)
        self.assertAlmostEqual(wheel, ground, delta=3)

    def test_different_stint_reproduces_the_previous_pit_conflict(self):
        old = reference(ROOT, phone=LEGACY_RC_ZERO)
        self.assertEqual(runs(old.unavailable), [(32, 355)])
        i = np.argmin(abs(TIMES - 4))
        self.assertGreater(self.ref.mph[i], 9.0)
        self.assertEqual(old.gps_mps[i], 0.0)
        self.assertGreater(self.ref.gps_mps[i], 4.0)

    def test_accelerations_and_gear_shifts_have_known_coverage(self):
        self.assertEqual(runs(np.isnan(self.ref.lateral_g)), [(0, 54)])
        self.assertTrue(np.isfinite(self.ref.longitudinal_g).all())
        changes = np.flatnonzero(np.diff(self.ref.gear)) + 1
        np.testing.assert_allclose(TIMES[changes], [1.602, 17.084, 86.053, 89.489], atol=0.001)
        self.assertGreater(self.ref.brake.max(), 60.0)

    def test_log_brackets_the_two_corner_pauses(self):
        for a, b in [(77.82, 79.01), (79.72, 81.41)]:
            use = (TIMES >= a) & (TIMES <= b)
            self.assertGreater(self.ref.gps_mps[use].min(), 9.0)
            self.assertGreater(self.ref.mph[use].min(), 24.0)
            self.assertGreater(np.linalg.norm(self.ref.gps_xy[use][-1] - self.ref.gps_xy[use][0]), 12.0)


class EncoderProbeTests(unittest.TestCase):
    def test_real_frame_accepts_available_software_encoder(self):
        with tempfile.TemporaryFile() as log:
            self.assertTrue(can_encode_frame("ffmpeg", 320, 180, FPS, ["-c:v", "libx264"], log))

    def test_unavailable_codec_signals_fallback_and_records_diagnostic(self):
        with tempfile.TemporaryFile() as log:
            self.assertFalse(
                can_encode_frame("ffmpeg", 320, 180, FPS, ["-c:v", "missing_encoder"], log)
            )
            log.seek(0)
            self.assertGreater(len(log.read()), 0)
