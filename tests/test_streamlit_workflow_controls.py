import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from streamlit_app import (
    column_selection,
    evaluation_mapping_editor,
    session_management,
)
from streamlit_app.field_constraints import render_field_constraints_editor
from streamlit_app.evaluation_mappings import (
    prepare_evaluation_data,
    sanitize_evaluation_mappings,
)


def fake_streamlit(state=None):
    ui = MagicMock()
    ui.session_state = {} if state is None else state
    ui.columns.side_effect = lambda widths: [
        MagicMock() for _ in range(widths if isinstance(widths, int) else len(widths))
    ]
    ui.checkbox.side_effect = lambda label, **kwargs: ui.session_state.get(
        kwargs.get("key"), kwargs.get("value", False)
    )
    ui.multiselect.side_effect = lambda label, options, **kwargs: ui.session_state.get(
        kwargs.get("key"), kwargs.get("default", [])
    )
    ui.selectbox.side_effect = lambda label, options, **kwargs: ui.session_state.get(
        kwargs.get("key"), options[kwargs.get("index", 0)]
    )
    ui.text_input.side_effect = lambda label, **kwargs: ui.session_state.get(
        kwargs.get("key"), kwargs.get("value", "")
    )
    ui.text_area.side_effect = lambda label, **kwargs: ui.session_state.get(
        kwargs.get("key"), kwargs.get("value", "")
    )
    ui.button.return_value = False
    return ui


class WorkflowControlTests(unittest.TestCase):
    def test_field_controls_render_and_gate_survives_rerun(self):
        from streamlit.testing.v1 import AppTest

        fixture = Path(__file__).parent / "fixtures" / "workflow_controls_app.py"
        app = AppTest.from_file(str(fixture)).run()
        self.assertFalse(app.exception)
        app.selectbox(key="primary_label_field_input").select("Clarity").run()
        self.assertFalse(app.exception)
        app.multiselect(key="gate_targets_input").set_value(["Divergence"]).run()
        self.assertFalse(app.exception)
        self.assertEqual(json.loads(app.json[-1].value)["gate"], {"0": ["Divergence"]})

    def test_default_row_selection_keeps_missing_labels_and_french_text(self):
        frame = pd.DataFrame(
            {
                "question": [" Où est l’abeille ? ", "??", "Unlabeled"],
                "clarity": [1, 0, None],
                "divergence": [2, None, None],
            }
        )
        ui = fake_streamlit(
            {
                "annotation_columns": ["clarity", "divergence"],
                "selected_columns": ["question"],
            }
        )
        app = SimpleNamespace(
            column_renames={}, column_descriptions={}, text_columns=[]
        )
        with patch.object(column_selection, "st", ui):
            processed = column_selection.select_rename_describe_columns(app, frame)
        self.assertEqual(len(processed), 3)
        self.assertEqual(processed.loc[0, "question"], "Où est l’abeille ?")
        self.assertEqual(len(app.original_data), 3)

    def test_filtering_requires_explicit_opt_in(self):
        frame = pd.DataFrame({"question": ["a", "b"], "human": [1, None]})
        ui = fake_streamlit(
            {
                "annotation_columns": ["human"],
                "selected_columns": ["question"],
                "require_complete_annotations": True,
            }
        )
        app = SimpleNamespace(
            column_renames={}, column_descriptions={}, text_columns=[]
        )
        with patch.object(column_selection, "st", ui):
            processed = column_selection.select_rename_describe_columns(app, frame)
        self.assertEqual(len(processed), 1)

    def test_execution_settings_round_trip(self):
        app = SimpleNamespace(
            temperature=0.3,
            max_tokens=4000,
            n_runs=3,
            n_completions=3,
            primary_label_field="Clarity",
            null_fields_when_primary={"0": ["Divergence"]},
        )
        ui = fake_streamlit()
        with patch.object(session_management, "st", ui):
            saved = session_management._execution_settings(app)
            ui.session_state["temperature_step5"] = 1.9
            restored = SimpleNamespace()
            session_management._restore_execution_settings(restored, saved)
        self.assertEqual(restored.max_tokens, 4000)
        self.assertEqual(ui.session_state["n_completions_input"], 3)
        self.assertEqual(restored.null_fields_when_primary, {"0": ["Divergence"]})
        self.assertNotIn("temperature_step5", ui.session_state)
        self.assertNotIn("api_key", saved)

    def test_mapping_editor_retains_metric_settings(self):
        mapping = {
            "id": "d",
            "name": "Divergence",
            "llm_field": "Divergence",
            "human_columns": ["a", "b"],
            "label_type": "Integer",
            "kappa_weights": "linear",
            "kripp_level_of_measurement": "ordinal",
        }
        ui = fake_streamlit()
        with patch.object(evaluation_mapping_editor, "st", ui):
            results = evaluation_mapping_editor.render_evaluation_mapping_editor(
                selected_fields=["Divergence"],
                annotation_columns=["a", "b"],
                raw_mappings=[mapping],
            )
        self.assertEqual(results[0]["kappa_weights"], "linear")
        self.assertEqual(results[0]["kripp_level_of_measurement"], "ordinal")

    def test_metric_changes_invalidate_mapping_signature(self):
        first = {
            "id": "d",
            "kappa_weights": None,
            "kripp_level_of_measurement": "ordinal",
        }
        second = {**first, "kappa_weights": "linear"}
        self.assertNotEqual(
            evaluation_mapping_editor._serialize_mappings([first]),
            evaluation_mapping_editor._serialize_mappings([second]),
        )

    def test_constraints_default_numeric_for_label_mappings(self):
        app = SimpleNamespace(
            selected_fields=["Reasoning", "Score"],
            field_types={},
            field_enums={},
            evaluation_mappings=[{"llm_field": "Score", "label_type": "Integer"}],
        )
        ui = fake_streamlit()
        with patch("streamlit_app.field_constraints.st", ui):
            render_field_constraints_editor(app, 4)
        self.assertEqual(app.field_types, {"Reasoning": "string", "Score": "number"})

    def test_configured_labels_reject_outliers_and_keep_absent_class(self):
        mapping = {
            "llm_field": "Divergence",
            "human_columns": ["human"],
            "label_type": "Integer",
            "allowed_labels": [0, 1, 2],
        }
        data = pd.DataFrame({"Divergence": [0, 1, 99, 1], "human": [0, 1, 1, 99]})
        prepared = prepare_evaluation_data(data, mapping)
        self.assertEqual(prepared.labels, [0, 1, 2])
        self.assertEqual(len(prepared.analysis_data), 2)
        self.assertEqual(
            prepared.invalid_label_counts, {"ModelPrediction": 1, "human": 1}
        )
        self.assertEqual(prepared.missing_prediction_count, 1)
        self.assertEqual(prepared.input_row_count, 4)
        self.assertTrue(any("out-of-range" in warning for warning in prepared.warnings))

    def test_notebook_primary_prediction_does_not_override_selected_dimension(self):
        data = pd.DataFrame(
            {"ModelPrediction": [0, 0], "Divergence": [1, 2], "human": [1, 2]}
        )
        mapping = {
            "llm_field": "Divergence",
            "human_columns": ["human"],
            "label_type": "Integer",
        }
        prepared = prepare_evaluation_data(data, mapping)
        self.assertFalse(prepared.analysis_data.columns.duplicated().any())
        self.assertEqual(prepared.analysis_data["ModelPrediction"].tolist(), [1, 2])

    def test_sanitizer_retains_allowed_labels(self):
        mappings = sanitize_evaluation_mappings(
            [
                {
                    "llm_field": "score",
                    "human_columns": ["human"],
                    "label_type": "Integer",
                    "allowed_labels": [0, 1, 2],
                }
            ],
            selected_fields=["score"],
            annotation_columns=["human"],
        )
        self.assertEqual(mappings[0]["allowed_labels"], [0, 1, 2])

    def test_fractional_values_are_not_truncated_to_integer_labels(self):
        prepared = prepare_evaluation_data(
            pd.DataFrame({"score": [0, 1.9], "human": [0, 1]}),
            {
                "llm_field": "score",
                "human_columns": ["human"],
                "label_type": "Integer",
                "allowed_labels": [0, 1],
            },
        )
        self.assertEqual(len(prepared.analysis_data), 1)
        self.assertEqual(prepared.missing_prediction_count, 1)

    def test_text_label_encoding_preserves_configured_order_and_absent_class(self):
        prepared = prepare_evaluation_data(
            pd.DataFrame({"score": ["low", "high"], "human": ["low", "high"]}),
            {
                "llm_field": "score",
                "human_columns": ["human"],
                "label_type": "Text",
                "allowed_labels": ["low", "middle", "high"],
            },
            encode_text_for_krippendorff=True,
        )
        self.assertEqual(prepared.labels, [0, 1, 2])
        self.assertEqual(prepared.analysis_data["ModelPrediction"].tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
