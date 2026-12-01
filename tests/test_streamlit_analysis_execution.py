import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

import streamlit_app.analysis as analysis


class AnalysisExecutionTests(unittest.TestCase):
    def setUp(self):
        self.ui = MagicMock()
        self.ui.session_state = {}
        self.ui_patch = patch.object(analysis, "st", self.ui)
        self.ui_patch.start()
        self.addCleanup(self.ui_patch.stop)

    def app(self, responses=None):
        data = pd.DataFrame({"question": ["a", "b", "c", "d"], "human": [1, 0, 1, 0]})
        client = MagicMock()
        client.get_response.side_effect = (
            responses
            or [(json.dumps({"Classification": 1}), {"prompt_tokens": 10})] * 20
        )
        return SimpleNamespace(
            data=data,
            original_data=data,
            processed_data=data.rename(columns={"question": "Question"}),
            selected_columns=["question"],
            column_renames={"question": "Question"},
            column_descriptions={"Question": "Child question"},
            text_columns=[],
            annotation_columns=["human"],
            codebook="Rate clarity.",
            examples="",
            selected_fields=["Classification"],
            field_types={"Classification": "number"},
            field_enums={"Classification": [0, 1]},
            evaluation_mappings=[
                {"llm_field": "Classification", "label_type": "Integer"}
            ],
            llm_client=client,
            selected_model="test-model",
            selected_provider="openrouter",
            temperature=0.8,
            max_tokens=1234,
            n_completions=1,
        )

    def test_settings_and_raw_answers_are_preserved(self):
        app = self.app()
        result, stopped = analysis._process_data_with_llm(
            app, app.processed_data.iloc[[1, 3]]
        )
        self.assertFalse(stopped)
        self.assertEqual(result["_source_index"].tolist(), [1, 3])
        self.assertEqual(result["annotation_status"].tolist(), ["ok", "ok"])
        self.assertEqual(
            app.llm_client.get_response.call_args.kwargs["temperature"], 0.8
        )
        self.assertEqual(
            app.llm_client.get_response.call_args.kwargs["max_tokens"], 1234
        )
        self.assertEqual(json.loads(result.iloc[0]["usage"])[0]["prompt_tokens"], 10)
        self.assertEqual(
            json.loads(result.iloc[0]["raw_response"])[0], '{"Classification": 1}'
        )

    def test_remaining_rows_use_source_identity_and_renamed_columns(self):
        app = self.app()
        result, _ = analysis._process_multiple_runs(
            app, app.processed_data.iloc[[1, 3]], 3
        )
        remaining = analysis._remaining_data(app, result[result["run"] == 3])
        self.assertEqual(remaining.index.tolist(), [0, 2])
        self.assertEqual(remaining["Question"].tolist(), ["a", "c"])

    def test_invalid_labels_are_recorded_as_errors_and_retryable(self):
        app = self.app([('{"Classification": 99}', {})])
        result, stopped = analysis._process_data_with_llm(
            app, app.processed_data.iloc[[0]]
        )
        self.assertTrue(stopped)
        self.assertEqual(result.iloc[0]["annotation_status"], "error")
        self.assertIsNone(result.iloc[0]["Classification"])
        self.assertIn("outside allowed labels", result.iloc[0]["annotation_error"])
        self.assertEqual(len(analysis._remaining_data(app, result)), 4)

    def test_fractional_integer_or_prose_are_not_silently_coerced(self):
        app = self.app()
        for value in [1.5, "label 1", True]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                analysis._validate_response({"Classification": value}, app)

    def test_gate_nulls_secondary_outputs(self):
        app = self.app()
        app.selected_fields += ["Divergence", "Divergence_Reasoning"]
        app.field_enums["Divergence"] = [0, 1, 2]
        app.primary_label_field = "Classification"
        app.null_fields_when_primary = {"0": ["Divergence", "Divergence_Reasoning"]}
        result = analysis._validate_response(
            {"Classification": 0, "Divergence": 99}, app
        )
        self.assertIsNone(result["Divergence"])
        self.assertIsNone(result["Divergence_Reasoning"])
        with self.assertRaises(ValueError):
            analysis._validate_response({"Classification": 1}, app)

    def test_three_completions_vote_within_each_run(self):
        responses = [
            (json.dumps({"Classification": label}), {}) for label in [0, 1, 1, 1, 0, 0]
        ]
        app = self.app(responses)
        app.n_completions = 3
        result, _ = analysis._process_multiple_runs(
            app, app.processed_data.iloc[[0]], 2
        )
        self.assertEqual(result["Classification"].tolist(), [1, 0])
        self.assertEqual(result["run"].tolist(), [1, 2])
        self.assertEqual(app.llm_client.get_response.call_count, 6)
        self.assertEqual(len(json.loads(result.iloc[0]["completion_records"])), 3)

    def test_two_agreeing_votes_survive_one_failed_completion(self):
        app = self.app(
            [
                ('{"Classification": 1}', {}),
                RuntimeError("request failed"),
                ('{"Classification": 1}', {}),
            ]
        )
        app.n_completions = 3
        result, _ = analysis._process_data_with_llm(app, app.processed_data.iloc[[0]])
        self.assertEqual(result.iloc[0]["annotation_status"], "ok")
        self.assertEqual(result.iloc[0]["Classification"], 1)
        self.assertIn("request failed", result.iloc[0]["annotation_error"])
        self.assertEqual(len(json.loads(result.iloc[0]["completion_records"])), 3)

    def test_no_requested_majority_after_failure_leaves_missing(self):
        app = self.app(
            [
                ('{"Classification": 0}', {}),
                RuntimeError("request failed"),
                ('{"Classification": 1}', {}),
            ]
        )
        app.n_completions = 3
        result, _ = analysis._process_data_with_llm(app, app.processed_data.iloc[[0]])
        self.assertEqual(result.iloc[0]["annotation_status"], "error")
        self.assertIsNone(result.iloc[0]["Classification"])

    def test_gated_none_votes_and_supporting_reasoning(self):
        app = self.app()
        app.selected_fields += ["Divergence", "Divergence_Reasoning", "Reasoning"]
        app.field_enums["Divergence"] = [0, 1, 2]
        app.primary_label_field = "Classification"
        result = analysis._combine_completions(
            [
                {
                    "Classification": 0,
                    "Reasoning": "unclear",
                    "Divergence": None,
                    "Divergence_Reasoning": None,
                },
                {
                    "Classification": 1,
                    "Reasoning": "clear",
                    "Divergence": 0,
                    "Divergence_Reasoning": "explicit",
                },
                {
                    "Classification": 1,
                    "Reasoning": "clear too",
                    "Divergence": 2,
                    "Divergence_Reasoning": "external",
                },
            ],
            app,
        )
        self.assertEqual(result["Classification"], 1)
        self.assertEqual(result["Reasoning"], "clear")
        self.assertIsNone(result["Divergence"])
        self.assertIsNone(result["Divergence_Reasoning"])

    def test_usage_namespace_is_preserved(self):
        self.assertEqual(
            analysis._usage_record(SimpleNamespace(total_tokens=15)),
            {"total_tokens": 15},
        )

    def test_first_run_early_stop_keeps_partial_results(self):
        app = self.app([RuntimeError("API unavailable")] * 4)
        result, stopped = analysis._process_multiple_runs(app, app.processed_data, 3)
        self.assertTrue(stopped)
        self.assertEqual(len(result), 4)
        self.assertEqual(result["run"].unique().tolist(), [1])
        self.assertTrue((result["annotation_status"] == "error").all())
        self.assertEqual(len(self.ui.session_state["partial_results_df"]), 4)

    def test_empty_frame_and_legacy_remaining_are_safe(self):
        app = self.app()
        result, stopped = analysis._process_multiple_runs(
            app, app.processed_data.iloc[:0], 3
        )
        self.assertTrue(result.empty)
        self.assertFalse(stopped)
        with self.assertRaisesRegex(ValueError, "source row IDs"):
            analysis._remaining_data(app, pd.DataFrame({"Classification": [1]}))


if __name__ == "__main__":
    unittest.main()
