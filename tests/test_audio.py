"""Test real, unmodified engine audio plus controlled sync and load errors."""

import unittest
from pathlib import Path

import numpy as np

from tests.overlay_audit.acoustics import (
    audio_integrity,
    check_audio,
    check_load,
    engine_lags,
    lift_events,
)
from tests.overlay_audit.media import AUDIO_HZ, pcm
from tests.overlay_audit.reference import TIMES, reference
from tests.overlay_audit.results import Ledger

ROOT = Path(__file__).resolve().parents[1]


class AcousticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference(ROOT)
        cls.audio = pcm(ROOT / "GX010055.mp4")
        cls.rpm = np.round(cls.ref.rpm)
        cls.tps = np.round(cls.ref.throttle)

    def test_real_footage_has_four_cuts_and_five_sustained_pulls(self):
        log = Ledger()
        check_audio(log, self.audio, self.audio, self.ref, self.rpm, self.tps)
        self.assertEqual(log.failures, [])
        cuts = log.checks["audio.throttle_lifts"]["actual"]
        np.testing.assert_allclose(
            [c["audio_s"] for c in cuts], [20.420, 76.109, 85.485, 87.521], atol=0.12
        )
        pulls = log.checks["audio.full_load"]["actual"]
        self.assertEqual(len(pulls), 5)
        self.assertTrue(all(p["contrast_db"] >= 3 for p in pulls))

    def test_a_delayed_rpm_trace_is_rejected_in_all_four_quarters(self):
        wrong = np.roll(self.rpm, 9)
        estimates = engine_lags(self.audio, wrong)
        self.assertEqual(len(estimates), 4)
        self.assertTrue(all(0.27 < q["lag_s"] < 0.46 for q in estimates), estimates)

    def test_full_throttle_during_audible_lift_is_rejected(self):
        wrong = self.tps.copy()
        wrong[(TIMES > 76) & (TIMES < 77)] = 100
        cuts = lift_events(self.audio, self.ref, wrong)
        self.assertEqual([c["ok"] for c in cuts], [True, False, True, True])

    def test_spurious_full_load_while_coasting(self):
        wrong = self.tps.copy()
        wrong[(TIMES > 77) & (TIMES < 78)] = 100
        log = Ledger()
        check_load(log, self.audio, self.audio, self.ref, self.rpm, wrong)
        self.assertIn("audio.full_load", log.failures)
        bad = [r for r in log.checks["audio.full_load"]["actual"] if not r["ok"]]
        self.assertTrue(any(77 <= r["start_s"] < 77.1 for r in bad), bad)

    def test_muted_output_when_accelerating_is_localized(self):
        wrong = self.audio.copy()
        wrong[73 * AUDIO_HZ : round(73.6 * AUDIO_HZ)] = 0
        log = Ledger()
        audio_integrity(log, self.audio, wrong)
        check_load(log, self.audio, wrong, self.ref, self.rpm, self.tps)
        self.assertIn("audio.full_load", log.failures)
        for name in ("audio.source", "audio.full_load_signal"):
            self.assertIn(name, log.failures)
            spans = log.checks[name]["intervals_s"]
            self.assertEqual(len(spans), 1)
            np.testing.assert_allclose(spans[0], (73, 73.6), atol=0.11)

    def test_wrong_soundtrack_timing_level_duration_and_signal(self):
        damaged = self.audio.copy()
        damaged[:20] = np.nan
        for output in (
            np.roll(self.audio, AUDIO_HZ // 4),
            -self.audio,
            self.audio * 0.4,
            np.zeros_like(self.audio),
            self.audio[:-AUDIO_HZ],
            damaged,
        ):
            log = Ledger()
            audio_integrity(log, self.audio, output)
            self.assertIn("audio.source", log.failures)

    def test_silence_cannot_calibrate_an_engine(self):
        zeros = np.zeros(AUDIO_HZ)
        log = Ledger()
        audio_integrity(log, zeros, zeros)
        self.assertIn("audio.source", log.failures)
        self.assertTrue(
            all(q["contrast"] < 0.10 for q in engine_lags(np.zeros_like(self.audio), self.rpm))
        )

    def test_unreadable_display_is_never_filled_from_the_reference(self):
        wrong = self.rpm.copy()
        wrong[10] = np.nan
        log = Ledger()
        check_audio(log, self.audio, self.audio, self.ref, wrong, self.tps)
        self.assertIn("audio.rpm", log.failures)
