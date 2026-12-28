"""End-to-end matches with known clocks, misleading names, ties and imperfect logs."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from tests.overlay_audit.display import dashboard
from tests.overlay_audit.layout import LAYOUTS
from tests.overlay_audit.reference import ECU_ZERO, RC_ZERO, SESSION
from track_overlay.match import load_alignment, match_folder
from track_overlay.racechrono import _load_racechrono_csv
from track_overlay.recordings import read_log, samples

ROOT = Path(__file__).resolve().parents[1]
EPOCH = 1_700_323_013.25
DURATION = 18


def rpm(t):
    return 3800 + 1080 * np.sin(0.95 * t) + 740 * np.cos(0.062 * t * t) + 440 * np.sin(1.71 * t)


def speed(t):
    return 14.0 + 4 * np.sin(t * 0.73) + 3 * np.sin(t * 0.059 * t) + 2 * np.cos(1.38 * t)


def camera(path, start, size="160x90"):
    """An actual MP4 with AAC engine harmonics and no identifying metadata."""
    rate = 16000
    t = np.arange(rate * DURATION) / rate
    phase = np.cumsum(rpm(t + start)) * (2 * np.pi / (60 * rate))
    signal = sum(np.sin(k * phase) for k in (1.5, 3, 4.5, 6)) / 5
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "f32le", "-ar", str(rate),
        "-ac", "1", "-i", "pipe:0", "-f", "lavfi", "-i", f"color=size={size}:rate=10",
        "-t", str(DURATION), "-c:a", "aac", "-c:v", "libx264", "-threads:v", "1", str(path),
    ], input=signal.astype("<f4").tobytes(), check=True)


def logs(ecu, phone, reverse=False):
    # A different course, different channel order, an unrelated clock origin
    # and a second, misleading calculated-speed channel.
    with ecu.open("w", newline="") as f, phone.open("w", newline="") as g:
        f.write("%DataLog%\r\nSoftware : Haltech NSP\r\nChannel : Vehicle Speed\r\n"
                "Channel : RPM\r\nChannel : Throttle Position\r\n")
        g.write("Format,3\nTrack name,Another circuit\n"
                "timestamp,speed,longitude,latitude,speed,lap_number\n"
                "unix time,m/s,deg,deg,m/s,\n,calc,100: gps,100: gps,100: gps,\n")
        for i in range(1201):
            t = i / 20
            x = 60 - t if reverse else t
            f.write(f"14:{int(t // 60):02}:{t % 60:06.3f},{speed(x)*36:.5f},{rpm(x):.3f},557\r\n")
            g.write(f"{EPOCH+t:.3f},0,{-4+0.001*np.sin(t/6)},"
                    f"{53+0.001*np.cos(t/6)},{speed(x):.6f},1\n")


class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.base = Path(temp.name)
        cls.inputs = cls.base / "loose files"
        a, b = cls.inputs / "1", cls.inputs / "2"
        a.mkdir(parents=True)
        b.mkdir()
        cls.early, cls.late = b / "clip.MP4", a / "clip.MP4"
        camera(cls.early, 7.183)
        camera(cls.late, 32.715)
        cls.ecu, cls.phone = b / "phone.CSV", b / "engine.csv"
        logs(cls.ecu, cls.phone)
        logs(a / "clip.csv", a / "engine.csv", reverse=True)
        shutil.copyfile(cls.ecu, b / "z-copy.csv")
        shutil.copyfile(cls.early, b / "z-copy.mp4")
        (a / "notes.csv").write_text("this,is,unrelated\n")
        (a / "dataMarks.txt").write_text("INVALID ON PURPOSE")

    def test_shuffled_competing_logs_and_two_clips_share_a_drive(self):
        output = self.base / "matched"
        result = subprocess.run(
            [sys.executable, str(ROOT / "newMain.py"), "--auto", str(self.inputs),
             str(self.late), "--match-only", "-o", str(output)],
            cwd=self.base, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads((output / "report.json").read_text())
        self.assertEqual(len(report["aliases"]), 2)
        self.assertEqual(len(report["skipped_csv"]), 1)
        self.assertEqual(len(report["clips"]), 2)
        starts = {self.late: 32.715, self.early: 7.183}
        for item in report["clips"]:
            self.assertEqual(item["status"], "matched")
            self.assertEqual(Path(item["haltech"]), self.ecu)
            self.assertEqual(Path(item["racechrono"]), self.phone)
            origin = starts.pop(Path(item["video"]))
            self.assertAlmostEqual(item["ecu_start_s"], origin, delta=0.07)
            self.assertAlmostEqual(item["phone_start_unix_s"], EPOCH + origin, delta=0.08)
            out = output / item["folder"]
            match, destination = load_alignment(out / "match.json")
            self.assertEqual(match["video"], item["video"])
            self.assertFalse(destination.exists())
            for name, start in [("haltech", origin), ("racechrono", EPOCH + origin)]:
                self.assertEqual(item[name + "_rows"]["rows"], 360)
                self.assertEqual(len(read_log(out / (name + ".csv")).seconds), 360)
                self.assertAlmostEqual(item[name + "_rows"]["first_s"], start, delta=0.1)
            destination.write_bytes(b"never replace")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                load_alignment(out / "match.json")
        self.assertFalse(starts)
        with self.assertRaisesRegex(ValueError, "empty"):
            match_folder(self.inputs, output)

    def test_different_files_with_identical_evidence_require_review(self):
        for original, label in [(self.ecu, "haltech"), (self.phone, "racechrono")]:
            with self.subTest(label=label):
                extra = self.base / ("second-" + label + ".csv")
                extra.write_bytes(b"New description\n" + original.read_bytes())
                out = self.base / ("tie-" + label)
                with redirect_stdout(io.StringIO()):
                    report = match_folder([self.early, self.phone, extra, self.ecu], out, render=False)
                item, = report["clips"]
                self.assertEqual(item["status"], "review", item)
                self.assertIn("Ambiguous", item["reason"])
                self.assertEqual(list(out.iterdir()), [out / "report.json"])

    def test_bad_camera_does_not_hide_another_match(self):
        bad = self.base / "a-broken.mp4"
        bad.write_bytes(b"truncated")
        with redirect_stdout(io.StringIO()):
            report = match_folder([bad, self.phone, self.ecu, self.early], self.base / "mixed",
                                  render=False)
        self.assertCountEqual([c["status"] for c in report["clips"]], ["matched", "review"])

    def test_saved_alignment_requires_unchanged_sources(self):
        local = self.base / "temp.csv"
        shutil.copyfile(self.ecu, local)
        out = self.base / "later"
        with redirect_stdout(io.StringIO()):
            report = match_folder([self.early, local, self.phone], out, render=False)
        match = out / report["clips"][0]["folder"] / "match.json"
        local.write_text("new recording\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            load_alignment(match)
        self.assertFalse((match.parent / "overlay.mp4").exists())

    def test_new_circuit_hd_render_uses_measured_speed_and_throttle(self):
        # The speeds stay below 100 km/h throughout the file. Channels for
        # limiter status and target position are not the actual measurements.
        source = self.base / "course.mp4"
        camera(source, 7.183, size="1280x720")
        ecu = self.base / "ordered.csv"
        lines = self.ecu.read_text().splitlines()
        prefix = ["Channel : Vehicle Speed Limiter Active", "Channel : Throttle Position Target"]
        rows = [line.replace(",", ",0,0,", 1) for line in lines[5:]]
        ecu.write_text("\n".join(lines[:2] + prefix + lines[2:5] + rows) + "\n")
        out = self.base / "render"
        with redirect_stdout(io.StringIO()):
            report = match_folder([source, ecu, self.phone], out, height=720)
        clip, = report["clips"]
        self.assertEqual(clip["status"], "rendered", clip)
        cap = cv2.VideoCapture(str(out / clip["folder"] / "overlay.mp4"))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FRAME_COUNT), DURATION * 10)
            success, image = cap.read()
            self.assertTrue(success)
            self.assertEqual(image.shape[:2], (720, 1280))
        finally:
            cap.release()
        x, y, w, h = LAYOUTS[720].readouts
        panel = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        decoded = dashboard(panel[None], height=720)
        self.assertEqual(decoded["throttle"][0][0], 56)
        mph = speed(clip["ecu_start_s"]) * 2.2369363
        self.assertAlmostEqual(decoded["mph"][0][0], mph, delta=0.1)

    def test_bundled_clip_matches_without_marks(self):
        with redirect_stdout(io.StringIO()):
            report = match_folder([ROOT / SESSION, ROOT / "GX010056.mp4", ROOT / "GX010055.csv"],
                                  self.base / "real", render=False)
        clip, = report["clips"]
        self.assertEqual(clip["status"], "matched", clip)
        self.assertAlmostEqual(clip["ecu_start_s"], ECU_ZERO, delta=0.12)
        self.assertAlmostEqual(clip["phone_start_unix_s"], RC_ZERO, delta=0.25)
        self.assertTrue(clip["surrounding_drive"]["accepted"])
        self.assertGreater(clip["surrounding_drive"]["score"], 0.98)
        self.assertGreater(clip["surrounding_drive"]["score"]
                           - clip["surrounding_drive"]["runner_up"], 0.2)
        self.assertLess(clip["haltech_rows"]["rows"], 3000)
        self.assertGreater(clip["racechrono_rows"]["rows"], 2000)


class WindowTests(unittest.TestCase):
    def test_receiver_and_calculated_rows_share_a_timestamp(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "day.csv"
            path.write_text(
                "timestamp,speed,latitude,longitude,speed,lap_number,lateral_acc\n"
                "unix time,m/s,deg,deg,m/s,,G\n,calc,100: gps,100: gps,100: gps,,calc\n"
                "200,,51.03,-1.1,14,2,\n200,15,,,,3,0.5\n"
                "201,,51.04,-1.1,16,3,\n201,17,,,,,0.4\n"
            )
            phone = _load_racechrono_csv(path)
            np.testing.assert_array_equal(phone["gps_speed_mps"], [14, 16])
            np.testing.assert_allclose(phone["speed_mph"], np.array([15, 17]) * 2.2369363)
            np.testing.assert_array_equal(phone["gps_lat"], [51.03, 51.04])
            np.testing.assert_array_equal(phone["lap_number"], [3, 3])
            np.testing.assert_array_equal(phone["lat_g"], [0.5, 0.4])
            np.testing.assert_array_equal(read_log(path).speed[::2], [14, 16])

    def test_half_open_raw_rows_keep_original_units_duplicates_and_blanks(self):
        header = b"\xef\xbb\xbf%DataLog%\r\nChannel : RPM\r\nChannel : Vehicle Speed\r\n"
        body = [b"23:41:00.000,500,0\r\n", b"23:41:00.001,1500,\r\n",
                b"23:41:00.001,,36\r\n", b"23:41:00.002,2000,72\r\n"]
        with tempfile.TemporaryDirectory() as temp:
            src, out = Path(temp) / "trace.csv", Path(temp) / "cut.csv"
            src.write_bytes(header + b"".join(body))
            log = read_log(src)
            self.assertEqual(log.window(0.001, 0.001, out)["rows"], 2)
            self.assertEqual(out.read_bytes(), header + body[1] + body[2])
            self.assertEqual(src.read_bytes(), header + b"".join(body))
            with self.assertRaises(FileExistsError):
                log.window(0, 0.1, out)

    def test_order_and_duplicates_preserve_the_last_finite_observation(self):
        clock = np.array([3., 1., 2., 1., 1., np.nan])
        values = np.array([30., 1., 20., 10., np.nan, 99.])
        when, x = samples(clock, values)
        np.testing.assert_array_equal(when, [1, 2, 3])
        np.testing.assert_array_equal(x, [10, 20, 30])
