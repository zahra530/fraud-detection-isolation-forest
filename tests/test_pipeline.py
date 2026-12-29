"""Unit tests for the fraud detection pipeline. Run: python3 -m unittest"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.data import load, summarise
from src.evaluate import report
from src.model import FEATURES, train


def tiny_frame(rows: int = 400, frauds: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, len(FEATURES))), columns=FEATURES)
    frame["Amount"] = rng.uniform(1, 500, rows)
    frame["Class"] = 0
    frame.loc[: frauds - 1, "Class"] = 1
    frame.loc[: frauds - 1, "Amount"] = 4000  # frauds sit in the tail on purpose
    return frame


class DataTests(unittest.TestCase):
    def test_summarise_counts_frauds(self):
        summary = summarise(tiny_frame(rows=100, frauds=5))
        self.assertEqual(summary["rows"], 100)
        self.assertEqual(summary["frauds"], 5)
        self.assertAlmostEqual(summary["fraud_rate_pct"], 5.0)

    def test_load_rejects_a_frame_without_class(self):
        frame = tiny_frame().drop(columns=["Class"])
        frame.to_csv("/tmp/bad.csv", index=False)
        with self.assertRaises(ValueError):
            load("/tmp/bad.csv")


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.frame = tiny_frame()
        self.detector = train(self.frame, contamination=0.02)

    def test_scores_are_higher_for_the_tail_rows(self):
        scores = self.detector.score(self.frame)
        self.assertEqual(len(scores), len(self.frame))
        self.assertGreater(scores[:8].mean(), scores[8:].mean())

    def test_flag_is_the_union_of_model_and_rule(self):
        flags = self.detector.flag(self.frame)
        by_model = self.detector.score(self.frame) >= self.detector.threshold
        by_rule = self.frame["Amount"].to_numpy() >= self.detector.amount_rule
        self.assertTrue(np.array_equal(flags, by_model | by_rule))

    def test_amount_rule_catches_the_high_value_rows(self):
        flags = self.detector.flag(self.frame)
        self.assertTrue(flags[:8].all())


class EvaluateTests(unittest.TestCase):
    def test_report_counts_matches(self):
        y_true = np.array([1, 1, 0, 0, 0, 0])
        flags = np.array([True, False, True, False, False, False])
        scores = np.array([0.9, 0.4, 0.8, 0.1, 0.2, 0.3])
        result = report(y_true, flags, scores)
        self.assertEqual(result.alerts, 2)
        self.assertEqual(result.caught, 1)
        self.assertEqual(result.missed, 1)
        self.assertEqual(result.false_alarms, 1)
        self.assertAlmostEqual(result.precision, 0.5)
        self.assertAlmostEqual(result.recall, 0.5)


if __name__ == "__main__":
    unittest.main()
