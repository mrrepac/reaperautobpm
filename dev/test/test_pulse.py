"""Focused regressions for dense percussion and metrical ambiguity."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine" / "src"))
import musical_analysis as analysis
import tempocnn_engine as engine


class PulseTests(unittest.TestCase):
    def test_octaves_are_compatible_but_unrelated_tempos_are_not(self):
        prediction = np.eye(256)[np.array([66, 132, 66, 95]) - engine.BPM_OFFSET]
        self.assertEqual(engine.window_agreement(prediction, 132), 0.25)
        self.assertEqual(engine.window_agreement(prediction, 132, allow_octaves=True), 0.75)

    def dense_grid(self, shift_middle=False, equal=False):
        # One main beat plus seven quieter subdivisions. The beat has less
        # than a quarter of the total weight yet recurs in each third.
        times = 0.025 + np.arange(120 * 8) / 16
        weights = np.ones_like(times)
        if not equal:
            weights[::8] = 1.6
        if shift_middle:
            weights[320:640:8] = 1
            weights[321:640:8] = 1.6
        with patch.object(analysis, "attacks", return_value=(times, weights)):
            return analysis.pulse_grid(np.zeros(60 * engine.SR), engine.SR, 120)

    def test_stable_phase_with_dense_percussion(self):
        bpm, anchor = self.dense_grid()
        self.assertAlmostEqual(bpm, 120)
        self.assertAlmostEqual(anchor, 0.025)

    def test_weak_grid_requires_consistent_phase(self):
        self.assertIsNone(self.dense_grid(shift_middle=True))

    def test_uniform_subdivisions_have_no_preferred_phase(self):
        self.assertIsNone(self.dense_grid(equal=True))


if __name__ == "__main__":
    unittest.main()
