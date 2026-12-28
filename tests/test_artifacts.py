"""Ensure a missing track, partial output or interrupted run cannot look green."""

import csv
import io
import json
import subprocess as sp
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from tests.check_render import ROOT, main
from tests.overlay_audit.media import probe
from tests.overlay_audit.reference import COUNT, FPS
from tests.overlay_audit.results import Ledger, begin_report


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="overlay-artifacts-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def sample(self, *options):
        result = self.folder / "partial.mp4"
        sp.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(ROOT / "GX010055.mp4"),
                "-c",
                "copy",
                "-t",
                "0.4",
                *options,
                str(result),
            ],
            check=True,
        )
        return result

    def test_missing_audio_fails_the_container_check(self):
        with self.assertRaisesRegex(ValueError, "0 audio"):
            probe(self.sample("-an"))

    def test_truncated_output_fails_and_never_reuses_an_old_verdict(self):
        directory = self.folder / "report"
        trial = Ledger()
        mask = np.zeros(COUNT, bool)
        mask[150:162] = True
        trial.mask("example", mask, "Test interval", warning=True)
        trial.save(directory)
        report = directory / "report.json"
        self.assertTrue(json.loads(report.read_text())["passed"])
        begin_report(directory)
        self.assertFalse(json.loads(report.read_text())["passed"])
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            status = main(["--video", str(self.sample()), "--report", str(directory)])
        self.assertEqual(status, 2)
        info = json.loads(report.read_text())
        self.assertFalse(info["completed"])
        self.assertIn("media.container", info["failures"])
        self.assertEqual((directory / "frames.csv").read_text().splitlines(), ["frame,time_s"])

    def test_intervals_and_frame_table_have_identical_endpoints(self):
        ledger = Ledger()
        problem = np.zeros(COUNT, bool)
        problem[:2] = True
        problem[-1] = True
        ledger.mask("example", problem, "Check boundaries")
        ledger.columns["unknown"] = np.full(COUNT, np.nan)
        ledger.save(self.folder)
        report = json.loads((self.folder / "report.json").read_text())
        self.assertFalse(report["passed"])
        self.assertTrue(report["completed"])
        np.testing.assert_allclose(
            report["checks"]["example"]["intervals_s"],
            [[0, 2 / FPS], [(COUNT - 1) / FPS, COUNT / FPS]],
            atol=1e-6,
        )
        with (self.folder / "frames.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), COUNT)
        self.assertEqual([int(r["frame"]) for r in rows if r["example"] == "1"], [0, 1, COUNT - 1])
        self.assertEqual(rows[0]["unknown"], "")

    def test_no_overwrite_of_existing_render(self):
        existing = self.folder / "GX010055Final.mp4"
        existing.write_bytes(b"original")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--render", "--cpu", "--save-video", "--report", str(self.folder)])
        self.assertEqual(existing.read_bytes(), b"original")
