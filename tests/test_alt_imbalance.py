import unittest

import numpy as np
import pandas as pd
from scipy.stats import t

from qualitative_analysis.metrics.alt_imbalance import run_alt_test_ipw
from qualitative_analysis.metrics.alt_test import run_alt_test_general


class ImbalanceAwareAltTests(unittest.TestCase):
    columns = ["human_a", "human_b", "human_c"]

    def panel(self, truth, predictions):
        return pd.DataFrame(
            {**{c: truth for c in self.columns}, "ModelPrediction": predictions}
        )

    def test_weighted_statistic_matches_hand_calculation(self):
        frame = self.panel([0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0])
        result = run_alt_test_ipw(frame, self.columns, labels=[0, 1], epsilon=0.2)
        comparison = result["comparisons"][0]
        expected_mean = 0.375
        expected_variance = 0.375 * 0.625
        expected_n = 144 / 27
        statistic = (expected_mean - 0.2) / np.sqrt(expected_variance / expected_n)
        self.assertAlmostEqual(comparison["mean_difference"], expected_mean)
        self.assertAlmostEqual(comparison["weighted_variance"], expected_variance)
        self.assertAlmostEqual(comparison["effective_n"], expected_n)
        self.assertAlmostEqual(
            comparison["p_value"], t.cdf(statistic, df=expected_n - 1)
        )

    def test_majority_only_predictor_does_not_hide_minority_failure(self):
        frame = self.panel([0] * 2 + [1] * 98, [1] * 100)
        ordinary = run_alt_test_general(frame, self.columns, epsilon=0.2, verbose=False)
        weighted = run_alt_test_ipw(frame, self.columns, labels=[0, 1], epsilon=0.2)
        self.assertTrue(ordinary["passed_alt_test"])
        self.assertFalse(weighted["passed_alt_test"])
        self.assertAlmostEqual(weighted["comparisons"][0]["mean_difference"], 0.5)
        self.assertAlmostEqual(weighted["comparisons"][0]["effective_n"], 7.84)
        self.assertTrue(weighted["comparisons"][0]["low_effective_n"])

    def test_complete_perfect_predictions_have_no_false_failure(self):
        frame = self.panel([0] * 4 + [1] * 46, [0] * 4 + [1] * 46)
        result = run_alt_test_ipw(frame, self.columns, epsilon=0.2, labels=[0, 1])
        self.assertTrue(result["passed_alt_test"])
        self.assertEqual(result["pvals"], [0.0, 0.0, 0.0])
        at_boundary = run_alt_test_ipw(frame, self.columns, epsilon=0, labels=[0, 1])
        self.assertFalse(at_boundary["passed_alt_test"])

    def test_excluded_human_cannot_change_own_reference(self):
        frame = pd.DataFrame(
            {
                "human_a": [0, 1, 0, 1, 0, 1],
                "human_b": [0, 0, 0, 0, 0, 0],
                "human_c": [1, 1, 1, 1, 1, 1],
                "ModelPrediction": [1, 1, 1, 1, 1, 1],
            }
        )
        first = run_alt_test_ipw(frame, self.columns, random_state=42)
        changed = frame.copy()
        changed["human_a"] = 1 - changed["human_a"]
        second = run_alt_test_ipw(changed, self.columns, random_state=42)
        repeated = run_alt_test_ipw(frame, self.columns, random_state=42)
        self.assertEqual(
            first["comparisons"][0]["reference_labels"],
            second["comparisons"][0]["reference_labels"],
        )
        self.assertEqual(
            first["comparisons"][0]["class_counts"],
            second["comparisons"][0]["class_counts"],
        )
        self.assertEqual(first["pvals"], repeated["pvals"])
        self.assertEqual(first["comparisons"][0]["n_tied_references"], 6)

    def test_absent_reference_class_is_reported(self):
        frame = self.panel([1] * 10, [1] * 10)
        result = run_alt_test_ipw(frame, self.columns, labels=[0, 1])
        self.assertFalse(result["class_coverage_complete"])
        for comparison in result["comparisons"]:
            self.assertEqual(comparison["missing_reference_classes"], [0])

    def test_missing_predictions_and_human_panels_are_accounted_for(self):
        frame = self.panel([0, 0, 1, 1], [0, 0, 1, None])
        frame.loc[0, "human_c"] = np.nan
        result = run_alt_test_ipw(frame, self.columns, label_type="int")
        self.assertEqual(result["n_items"], 2)
        self.assertEqual(result["n_complete_reference_items"], 3)
        self.assertEqual(result["n_missing_model_predictions"], 1)

    def test_invalid_inputs_are_rejected(self):
        frame = self.panel([0, 1, 1], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "unconfigured label"):
            run_alt_test_ipw(frame, self.columns, labels=[0, 1])
        for epsilon in [-1, 2, np.nan]:
            with self.assertRaisesRegex(ValueError, "epsilon"):
                run_alt_test_ipw(frame, self.columns, epsilon=epsilon)
        with self.assertRaisesRegex(ValueError, "distinct human"):
            run_alt_test_ipw(frame, ["human_a"] * 3)


if __name__ == "__main__":
    unittest.main()
