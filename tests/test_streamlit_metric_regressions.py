"""Offline regression checks for the notebook-compatible metric dashboard."""

import contextlib
import io
import unittest
import warnings
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import streamlit_app.evaluation_dashboard as dashboard


class StreamlitMetricRegressionTests(unittest.TestCase):
    def setUp(self):
        self.mapping = {
            "id": "clarity",
            "name": "Clarity",
            "llm_field": "prediction",
            "human_columns": ["h1", "h2", "h3"],
            "label_type": "Integer",
        }

    def alt_result(self, runs=3, correct=False, **kwargs):
        frame = pd.DataFrame(
            [
                {
                    "run": run,
                    "prediction": i % 2 if correct else 1 - i % 2,
                    "h1": i % 2,
                    "h2": i % 2,
                    "h3": i % 2,
                }
                for run in range(1, runs + 1)
                for i in range(20)
            ]
        )
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", RuntimeWarning)
            return dashboard._compute_alt_test_result(
                frame, self.mapping, 0.2, 0.05, **kwargs
            )

    def render_alt(self, result):
        ui = MagicMock()
        ui.checkbox.return_value = True
        with patch.object(dashboard, "st", ui):
            dashboard._render_alt_test_results(
                [result],
                comparison_label="LLM field",
                comparison_entity_name="LLM",
                annotation_column_label="Humans",
                show_comparison_column=True,
                ui_key_prefix="test",
            )
        return ui

    def test_failed_runs_never_display_passed_or_crash_on_aggregate_nan(self):
        result = self.alt_result()
        self.assertTrue(pd.isna(result["result_row"]["passed_alt_test_train"]))
        self.assertEqual(dashboard._alt_pass_counts(result), (0, 3))
        ui = self.render_alt(result)
        summary = ui.table.call_args_list[0].args[0]
        self.assertEqual(summary.iloc[0]["Status"], "ALT passed in 0/3 runs")
        self.assertEqual(summary.iloc[0]["Pass rate"], "0.0%")
        ui.success.assert_not_called()

    def test_single_run_uses_real_decision_and_shows_details(self):
        result = self.alt_result(runs=1, correct=True)
        self.assertEqual(dashboard._alt_pass_counts(result), (1, 1))
        ui = self.render_alt(result)
        self.assertGreaterEqual(ui.table.call_count, 2)
        ui.success.assert_called_once()

    def test_by_correction_matches_backend_not_raw_p_value_threshold(self):
        rows = dashboard._build_alt_test_rows(
            ["a", "b", "c"], [0.04] * 3, 0.5, 0.05, "LLM"
        )
        self.assertEqual([row["RejectH0? (BY corrected)"] for row in rows], [False] * 3)
        self.assertNotIn("rho_h (Human advantage)", rows[0])
        self.assertEqual(
            dashboard._build_alt_test_rows(["a"], np.nan, 0.5, 0.05, "LLM"), []
        )

    def test_per_class_metrics_average_runs_with_unequal_coverage(self):
        frame = pd.DataFrame(
            {
                "run": [1] + [2] * 10,
                "prediction": [1] + [0] * 9 + [1],
                "human": [1] * 11,
            }
        )
        mapping = {**self.mapping, "human_columns": ["human"]}
        with contextlib.redirect_stdout(io.StringIO()):
            result = dashboard._compute_classification_result(frame, mapping)
        metrics = result["train_metrics"]["per_class_metrics"][1]["model"]
        self.assertAlmostEqual(metrics["recall"], 0.55)
        self.assertAlmostEqual(metrics["correct_count"], 1.0)
        self.assertAlmostEqual(metrics["missed_count"], 4.5)
        self.assertAlmostEqual(result["result_row"]["global_accuracy_train"], 0.55)

    def test_fractional_mean_counts_not_truncated(self):
        rows = dashboard._build_per_class_rows(
            {
                1: {
                    "model": {
                        "correct_count": 0.5,
                        "false_positives": 1.5,
                        "recall": 0.25,
                        "false_positive_fraction": 0.5,
                    }
                },
            },
            [1],
        )
        self.assertEqual(rows[0]["True Positives"], 0.5)
        self.assertEqual(rows[0]["False Positives"], 1.5)
        self.assertEqual(rows[0]["FP%"], "50.00%")

    def test_undefined_kripp_ci_is_inconclusive(self):
        result = {
            "kripp_results": {
                "scenario": {
                    "run_results": [
                        {"ci_lower": np.nan, "ci_upper": np.nan},
                        {"ci_lower": -0.01, "ci_upper": 0.02},
                    ]
                }
            }
        }
        self.assertEqual(dashboard._krippendorff_inconclusive_runs(result), 1)

    def test_kappa_summary_displays_majority_and_pairwise_ceiling(self):
        frame = pd.DataFrame(
            {
                "prediction": [0, 1, 0, 1],
                "h1": [0, 1, 0, 1],
                "h2": [0, 1, 1, 1],
                "h3": [0, 1, 0, 1],
            }
        )
        with contextlib.redirect_stdout(io.StringIO()):
            result = dashboard._compute_kappa_result(frame, self.mapping, None)
        ui = MagicMock()
        with patch.object(dashboard, "st", ui):
            dashboard._render_kappa_results(
                [result],
                None,
                comparison_label="LLM field",
                comparison_entity_name="LLM",
                annotation_column_label="Humans",
                show_comparison_column=True,
                ui_key_prefix="test",
                use_mapping_kappa_weights=False,
            )
        summary = ui.table.call_args_list[0].args[0]
        self.assertIn("Kappa vs majority / GT", summary)
        self.assertIn("Maximum mean model-human kappa", summary)
        self.assertNotEqual(summary.iloc[0]["Maximum mean model-human kappa"], "N/A")

    def test_ipw_uses_backend_and_retains_run_diagnostics(self):
        result = self.alt_result(correct=True, use_ipw=True)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(dashboard._alt_pass_counts(result), (3, 3))
        self.assertEqual(len(result["ipw_details"]), 3)
        ui = self.render_alt(result)
        self.assertGreaterEqual(ui.table.call_count, 7)

    def test_ipw_skips_continuous_mapping(self):
        frame = pd.DataFrame(
            {
                "prediction": [1.0, 2.0],
                "h1": [1.0, 2.0],
                "h2": [1.0, 2.0],
                "h3": [1.0, 2.0],
            }
        )
        mapping = {**self.mapping, "label_type": "Float"}
        result = dashboard._compute_alt_test_result(
            frame, mapping, 0.2, 0.05, use_ipw=True
        )
        self.assertEqual(result["status"], "skipped")


if __name__ == "__main__":
    unittest.main()
