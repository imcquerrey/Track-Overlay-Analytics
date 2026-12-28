"""Exercise clock matching without filenames, GPS positions or video."""

import unittest

import numpy as np

from track_overlay.speed_alignment import MIN_MARGIN, MIN_SCORE, speed_match


EPOCH = 1_700_000_000.017


def drive(t):
    """An asymmetric 60 s speed trace with several acceleration/braking events."""
    return np.interp(
        t,
        [0, 4, 9, 12, 16, 25, 28, 31, 35, 40, 43, 49, 54, 60],
        [0, 8, 24, 10, 15, 30, 16, 11, 24, 11, 14, 27, 19, 0],
    )


class SpeedAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.t = np.arange(601) / 10
        self.speed = drive(self.t)

    def assertRejected(self, result):
        self.assertFalse(result.accepted, result)
        self.assertIsNone(result.start_unix_s)
        self.assertTrue(result.reason)

    def test_recovers_fractional_time_from_noisy_irregular_samples(self):
        rng = np.random.default_rng(7)
        ecu = np.cumsum(rng.uniform(0.04, 0.06, 2000))
        phone = np.cumsum(rng.uniform(0.13, 0.27, 1200))
        measured = drive(phone - 91.372) * 1.025 + rng.normal(0, 0.12, len(phone))
        result = speed_match(ecu, drive(ecu - 13.25), 13.25, 60, EPOCH + phone, measured)
        self.assertTrue(result.accepted, result)
        self.assertAlmostEqual(result.start_unix_s, EPOCH + 91.372, delta=0.033)
        self.assertGreater(result.score, MIN_SCORE)
        self.assertGreater(result.score - result.runner_up, MIN_MARGIN)

    def test_global_normalization_would_pick_the_higher_variance_lap(self):
        t = np.arange(1600) / 10
        phone = drive(t - 5) + 1.45 * drive(t - 90)
        # A global z-score still leaves one window with a much larger amplitude.
        z_phone = (phone - phone.mean()) / phone.std()
        z_clip = (self.speed - self.speed.mean()) / self.speed.std()
        global_peak = np.argmax(np.correlate(z_phone, z_clip, "valid")) / 10
        self.assertAlmostEqual(global_peak, 90, delta=0.1)
        result = speed_match(self.t, self.speed, 0, 60, EPOCH + t, phone)
        self.assertTrue(result.accepted, result)
        self.assertAlmostEqual(result.start_unix_s, EPOCH + 5, delta=0.01)

    def test_identical_and_similar_repeated_laps_are_ambiguous(self):
        t = np.arange(1600) / 10
        for factor in (1.0, 1.03):
            with self.subTest(factor=factor):
                phone = drive(t - 5) + factor * drive(t - 90.03)
                result = speed_match(self.t, self.speed, 0, 60, EPOCH + t, phone)
                self.assertRejected(result)
                self.assertGreater(result.runner_up, MIN_SCORE)
                self.assertLess(result.score - result.runner_up, MIN_MARGIN)

    def test_separate_sessions_compete_without_filling_the_gap(self):
        # A huge timestamp gap must cost nothing to resample.
        clock = np.r_[self.t, self.t + 1e9]
        phone = np.r_[self.speed[::-1], self.speed]
        result = speed_match(self.t, self.speed, 0, 60, clock, phone)
        self.assertTrue(result.accepted, result)
        self.assertAlmostEqual(result.start_unix_s, 1e9)
        tied = speed_match(self.t, self.speed, 0, 60, clock, np.tile(self.speed, 2))
        self.assertRejected(tied)
        self.assertAlmostEqual(tied.runner_up, 1.0)

    def test_trace_must_be_informative_and_compatible(self):
        flat = np.full_like(self.t, 12.0)
        for ecu, phone in (
            (flat, self.speed),
            (self.speed, flat),
            (self.t, self.t),  # A steady ramp offers no acceleration landmarks.
            (self.speed, self.speed[::-1]),
            (self.speed, self.speed + 13),
            (self.speed, self.speed * 2.24),
        ):
            self.assertRejected(speed_match(self.t, ecu, 0, 60, EPOCH + self.t, phone))

    def test_no_extrapolation_or_interpolation_through_large_gaps(self):
        for keep in (self.t < 59, self.t > 1, abs(self.t - 30) > 2, self.t < 0):
            short_t, short_speed = self.t[keep], self.speed[keep]
            self.assertRejected(speed_match(self.t, self.speed, 0, 60, EPOCH + short_t, short_speed))
            self.assertRejected(speed_match(short_t, short_speed, 0, 60, EPOCH + self.t, self.speed))

    def test_partial_overlap_at_either_boundary_is_rejected_despite_high_score(self):
        for shift in (-0.5, 0.5):
            phone = drive(self.t + shift)
            result = speed_match(self.t, self.speed, 0, 60, EPOCH + self.t, phone)
            self.assertRejected(result)
            self.assertGreater(result.score, MIN_SCORE)

    def test_invalid_or_short_clip_has_no_match(self):
        for start, duration in ((np.nan, 60), (0, np.inf), (0, 0), (10, 6)):
            result = speed_match(self.t, self.speed, start, duration, EPOCH + self.t, self.speed)
            self.assertRejected(result)

    def test_short_clip_requires_stronger_evidence_and_keeps_both_scores(self):
        phone = np.arange(1000) / 10
        measured = drive(phone - 12.34)
        exact = speed_match(self.t, self.speed, 0, 25, EPOCH + phone, measured)
        self.assertTrue(exact.accepted, exact)
        weaker = speed_match(self.t, self.speed, 0, 25, EPOCH + phone, 1.12 * measured)
        self.assertRejected(weaker)
        self.assertGreater(weaker.score, MIN_SCORE)
        self.assertGreater(weaker.runner_up, 0)

    def test_sparse_but_continuous_phone_samples(self):
        t = np.arange(120.0)
        result = speed_match(self.t, self.speed, 0, 60, EPOCH + t, drive(t - 22))
        self.assertTrue(result.accepted, result)
        self.assertAlmostEqual(result.start_unix_s, EPOCH + 22, delta=0.01)

    def test_twenty_minutes_inside_a_long_recording(self):
        rng = np.random.default_rng(5)
        ecu = np.arange(12_001) / 10
        phone = np.arange(8 * 3600 * 5) / 5
        knots = np.arange(0, 1201, 4)
        speeds = rng.uniform(5, 35, len(knots))
        trace = np.interp(ecu, knots, speeds)
        measured = np.interp(phone - 18_234.576, knots, speeds)
        result = speed_match(ecu, trace, 0, 1200, EPOCH + phone, measured)
        self.assertTrue(result.accepted, result)
        self.assertAlmostEqual(result.start_unix_s, EPOCH + 18_234.576, delta=0.033)
