"""Render profiles, independent frame buffers and actual FFmpeg downscaling."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from track_overlay import drawing, settings
from track_overlay.tires import draw_tire_icon
from track_overlay.video_io import output_dimensions, start_ffmpeg_frame_reader


class ExportTests(unittest.TestCase):
    def test_default_and_optional_sizes(self):
        self.assertEqual(settings.OUTPUT_HEIGHT, 1080)
        for limit, size in [(1080, (1920, 1080)), (720, (1280, 720)), (None, (3840, 2160))]:
            self.assertEqual(output_dimensions(3840, 2160, limit), size)
        self.assertEqual(output_dimensions(2688, 2016, 1080), (1440, 1080))
        self.assertEqual(output_dimensions(1080, 1920, 720), (404, 720))
        self.assertEqual(output_dimensions(960, 540, 1080), (960, 540))
        self.assertEqual(output_dimensions(961, 541, 720), (960, 540))
        for bad in [(0, 1080, 720), (1920, 0, 720), (1920, 1080, 0)]:
            with self.assertRaises(ValueError):
                output_dimensions(*bad)

    def test_dashboard_fits_at_both_sizes(self):
        initial = drawing.UI_SCALE
        self.addCleanup(setattr, drawing, "UI_SCALE", initial)
        for w, h, scale in [(3840, 2160, 1.5), (1920, 1080, 1.0), (1280, 720, 0.75)]:
            self.assertAlmostEqual(drawing.configure_scale(w, h, settings.UI_SCALE), scale)
            self.assertEqual(drawing.S(240), round(240 * scale))
            # Width of the lap/G section and both pedal bars with their dashboard.
            self.assertLess(round((16 + 360 + 10 + 240) * 1.2 * scale) +
                            drawing.S(680 + 2 * (28 + 14) + 20), w)
            self.assertGreaterEqual(drawing.S(240), 180)
            self.assertLess(drawing.S(258 + 380 + 40), h)

    def test_fast_panel_matches_original_alpha_even_at_edges(self):
        original = np.arange(64 * 256 * 3).astype(np.uint8).reshape(64, 256, 3)
        for x, y in [(0, 0), (-12, -3), (191, 37), (300, 10)]:
            expected, actual = original.copy(), original.copy()
            drawing.alpha_blend(expected, drawing.panel_rgba(256, 64), x, y)
            drawing.shade_panel(actual, x, y, 256, 64)
            np.testing.assert_array_equal(expected, actual)

    def test_one_pixel_outlines_stay_inside_the_hd_crops(self):
        self.addCleanup(setattr, drawing, "UI_SCALE", drawing.UI_SCALE)
        data = dict.fromkeys(
            "rpm mph gear ign knock clt oil iat map tps fuel_psi fuel_pct wb lt".split(), "0"
        )
        for width, height in [(1920, 1080), (1280, 720)]:
            drawing.configure_scale(width, height, settings.UI_SCALE)
            w, h = drawing.S(680), drawing.S(300)
            panel = np.zeros((h, w, 3), np.uint8)
            drawing.draw_bottom_right(panel, data, 0, 0, w, h)
            w, h = drawing.S(76), drawing.S(120)
            tire = np.zeros((h, w, 3), np.uint8)
            draw_tire_icon(tire, w / 2, h / 2, w, h, (255, 0, 0), "24.2")
            for image in [panel, tire]:
                self.assertTrue((image[[0, -1], :] == 255).all())
                self.assertTrue((image[:, [0, -1]] == 255).all())

    def test_decoder_seek_and_frame_bound_at_export_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera test.mp4"
            subprocess.run([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                "color=blue:size=1920x1080:rate=10:duration=0.3", "-f", "lavfi", "-i",
                "color=red:size=1920x1080:rate=10:duration=0.4",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "libx264",
                "-threads", "2", "-preset", "ultrafast", str(path),
            ], check=True, timeout=30)
            proc, read = start_ffmpeg_frame_reader(str(path), 1280, 720, 10, 0.2, 2)
            try:
                blue, red = read(), read()
                self.assertIsNone(read())
                self.assertEqual(blue.shape, (720, 1280, 3))
                self.assertEqual(red.shape, blue.shape)
                self.assertGreater(blue[0, 0, 0], 240)
                self.assertGreater(red[0, 0, 2], 240)
                blue[:] = 0
                self.assertGreater(red[0, 0, 2], 240)
            finally:
                proc.stdout.close()
                proc.wait(timeout=10)
            self.assertEqual(proc.returncode, 0)
