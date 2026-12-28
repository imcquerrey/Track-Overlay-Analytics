"""Engine synchronization from sound alone, using independent synthetic clocks."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from track_overlay.engine_audio import analyze_audio, audio_match, clearly_better


RATE = 8000
DURATION = 18.375
START = 7.183


def _rpm(t):
    return 3900 + 1400 * np.sin(0.94 * t) + 780 * np.sin(1.7 * t) + 530 * np.cos(0.04 * t * t)


def _sound(orders):
    t = np.arange(round(RATE * DURATION)) / RATE
    phase = np.cumsum(_rpm(t + START)) * (2 * np.pi / (60 * RATE))
    noise = np.random.default_rng(32).normal(0, 0.1, len(t))
    return noise + sum(np.sin(order * phase) for order in orders)


def _analyze(audio, duration=DURATION):
    # WAV exercises the same FFmpeg pipe as a camera file, without a video encode.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "arbitrary sound.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            stream.writeframes(np.rint(audio * 5000).astype("<i2").tobytes())
        return analyze_audio(path, duration)


class EngineAudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The ECU samples are irregular and do not coincide with video frames.
        cls.times = np.random.default_rng(17).uniform(0.03, 0.08, 850).cumsum()
        cls.rpm = _rpm(cls.times)
        cls.fingerprint = _analyze(_sound([1.5, 3, 4.5, 6]))

    def test_searches_all_lags_and_reuses_fingerprint(self):
        wrong = audio_match(self.fingerprint, self.times, self.rpm[::-1])
        self.assertFalse(wrong.accepted, wrong)
        good = audio_match(self.fingerprint, self.times, self.rpm)
        self.assertTrue(good.accepted, good)
        self.assertAlmostEqual(good.start_s, START, delta=0.06)
        self.assertEqual(good.agreement, good.windows)
        self.assertTrue(clearly_better(good.score, max(wrong.score, good.runner_up)))

    def test_ten_seconds_of_changing_rpm_provide_enough_evidence(self):
        audio = _sound([1.5, 3, 4.5])[:10 * RATE]
        match = audio_match(_analyze(audio, 10), self.times, self.rpm)
        self.assertTrue(match.accepted, match)
        self.assertAlmostEqual(match.start_s, START, delta=0.06)

    def test_one_audible_order(self):
        match = audio_match(_analyze(_sound([2])), self.times, self.rpm)
        self.assertTrue(match.accepted, match)
        self.assertAlmostEqual(match.start_s, START, delta=0.06)

    def test_two_distinct_copies_of_same_drive_are_ambiguous(self):
        # A large gap must not create an equally large array of interpolated RPM.
        times = np.r_[self.times, self.times + 1_000_000.137]
        result = audio_match(self.fingerprint, times, np.tile(self.rpm, 2))
        self.assertFalse(result.accepted)
        self.assertIn("Ambiguous", result.reason)
        self.assertAlmostEqual(result.score, result.runner_up, delta=0.01)

    def test_requires_full_contiguous_coverage_but_allows_sensor_jitter(self):
        times = np.arange(0.06, DURATION - 0.03, 0.05)
        rpm = _rpm(times + START)
        match = audio_match(self.fingerprint, times, rpm)
        self.assertTrue(match.accepted, match)
        self.assertAlmostEqual(match.start_s, 0, delta=0.05)
        for mask in (times < DURATION - 0.5, abs(times - 10) > 0.5):
            missing = audio_match(self.fingerprint, times[mask], rpm[mask])
            self.assertFalse(missing.accepted, missing)
            self.assertIn("continuous", missing.reason)

    def test_rejects_partial_match_pinned_to_recording_edge(self):
        times = np.arange(0, DURATION + 2, 0.05)
        match = audio_match(self.fingerprint, times, _rpm(times + START + 0.08))
        self.assertFalse(match.accepted, match)
        self.assertIn("edges", match.reason)

    def test_a_strong_match_in_only_the_first_half_is_insufficient(self):
        rpm = np.where(self.times < START + DURATION / 2, self.rpm, self.rpm[::-1])
        match = audio_match(self.fingerprint, self.times, rpm)
        self.assertTrue(clearly_better(match.score, match.runner_up))
        self.assertEqual(match.agreement, 2)
        self.assertFalse(match.accepted, match)

    def test_noise_stationary_tone_and_constant_rpm_cannot_prove_timing(self):
        t = np.arange(round(RATE * DURATION)) / RATE
        for audio in (_sound([]), np.sin(2 * np.pi * 200 * t)):
            match = audio_match(_analyze(audio), self.times, self.rpm)
            self.assertFalse(match.accepted, match)
        constant = audio_match(self.fingerprint, self.times, np.full_like(self.times, 3400))
        self.assertFalse(constant.accepted, constant)

    def test_silent_missing_or_inadequate_audio(self):
        with self.assertRaisesRegex(ValueError, "silent"):
            _analyze(np.zeros(round(RATE * DURATION)))
        with self.assertRaisesRegex(ValueError, "cover"):
            _analyze(_sound([2])[:5 * RATE])
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "missing.mp4"
            with self.assertRaisesRegex(ValueError, "audio"):
                analyze_audio(missing, DURATION)
            with self.assertRaisesRegex(ValueError, "at least"):
                analyze_audio(missing, 9.99)

    def test_rejects_unordered_or_nonfinite_ecu_inputs(self):
        with self.assertRaises(ValueError):
            audio_match(self.fingerprint, [0, 1, 1], [1200, 1500, 1300])
        with self.assertRaises(ValueError):
            audio_match(self.fingerprint, [0, 1], [1200, np.nan])
