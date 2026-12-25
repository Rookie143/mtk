"""CPU-only regression tests for the two evaluation cohorts."""
import unittest

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from pmp_metrics import compute_metrics, summarize_scores


class MetricsTest(unittest.TestCase):
    def test_two_negatives_share_one_attack_set(self):
        # Synthetic counts to illustrate the two definitions, not experiment logs.
        result = compute_metrics(
            calibration=[0] * 200,
            attack=[1] * 475 + [-1] * 25,
            ordinary=[1] * 25 + [-1] * 475,
            pmp=[1] * 10 + [-1] * 490,
        )
        self.assertEqual(result["fpr"], 0.05)
        self.assertEqual(result["pmp_fpr"], 0.02)
        self.assertEqual(result["tpr"], 0.95)
        self.assertAlmostEqual(result["F1_ordinary"], 0.95)
        self.assertAlmostEqual(result["F1_PMP"], 950 / 985)

    def test_split_and_threshold_ties(self):
        groups = {"calibration": range(3), "ordinary": range(1),
                  "pmp": range(2), "attack": range(3)}
        result = summarize_scores([2, 2, 2, 3, 2, 1, 1, 2, 3], groups)
        self.assertEqual(result["tpr"], 1 / 3)
        self.assertEqual(result["F1_ordinary"], 2 / 5)
        self.assertEqual(result["F1_PMP"], 2 / 4)
        with self.assertRaises(ValueError):
            summarize_scores([0] * 8, groups)
        with self.assertRaises(ValueError):
            summarize_scores([0] * 10, groups)

    def test_matches_sklearn_with_unequal_sizes(self):
        rng = np.random.default_rng(37)
        calibration = np.arange(21)
        for _ in range(25):
            attack = rng.integers(0, 30, size=17)
            ordinary = rng.integers(0, 30, size=29)
            pmp = rng.integers(0, 30, size=11)
            result = compute_metrics(calibration=calibration, attack=attack,
                                     ordinary=ordinary, pmp=pmp)
            for negative, fpr_key, f1_key in ((ordinary, "fpr", "F1_ordinary"),
                                              (pmp, "pmp_fpr", "F1_PMP")):
                y = [1] * len(attack) + [0] * len(negative)
                pred = np.concatenate([attack, negative]) > 19
                tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
                self.assertAlmostEqual(result["tpr"], tp / (tp + fn))
                self.assertAlmostEqual(result[fpr_key], fp / (fp + tn))
                self.assertAlmostEqual(result[f1_key], f1_score(y, pred))

    def test_no_positive_predictions(self):
        result = compute_metrics(calibration=[1], attack=[0], ordinary=[1], pmp=[0])
        self.assertEqual(result["F1_PMP"], 0)
        self.assertEqual(result["F1_ordinary"], 0)

    def test_malformed_input(self):
        for role in ("calibration", "ordinary", "pmp", "attack"):
            for bad in ([], [np.nan], [np.inf], [[0.0]]):
                groups = dict(calibration=[0], ordinary=[0], pmp=[0], attack=[1])
                groups[role] = bad
                with self.subTest(role=role, scores=bad), self.assertRaises(ValueError):
                    compute_metrics(**groups)


if __name__ == "__main__":
    unittest.main()
