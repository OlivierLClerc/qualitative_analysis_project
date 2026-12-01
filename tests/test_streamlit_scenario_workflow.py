import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from qualitative_analysis.model_interaction import get_llm_client, use_session_clients
from streamlit_app.scenario_workflow import (
    build_scenario,
    execute_scenario,
    prepare_scenario_data,
    freeze_evaluated_scenario,
)


class ScenarioWorkflowTests(unittest.TestCase):
    def app(self):
        client = Mock()
        client.get_response.return_value = (
            '{"Clarity":1,"Divergence_Classification":2,"Divergence_Reasoning":"reason"}',
            SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        return SimpleNamespace(
            selected_fields=[
                "Clarity",
                "Divergence_Classification",
                "Divergence_Reasoning",
            ],
            field_enums={"Clarity": [0, 1], "Divergence_Classification": [0, 1, 2]},
            primary_label_field="Clarity",
            null_fields_when_primary={
                "0": ["Divergence_Classification", "Divergence_Reasoning"]
            },
            selected_provider="openai",
            selected_model="mock",
            temperature=0.2,
            max_tokens=1200,
            examples="",
            annotation_columns=["human"],
            llm_client=client,
            evaluation_mappings=[
                {"llm_field": "Clarity", "human_columns": ["human"]},
                {"llm_field": "Divergence_Classification", "human_columns": ["human"]},
            ],
        )

    def test_preparation_never_sends_reference_labels(self):
        data = pd.DataFrame({"question": ["Pourquoi ?"], "human": [1]}, index=[27])
        result = prepare_scenario_data(data, ["question"], ["human"])
        self.assertEqual(result.index.tolist(), [27])
        self.assertEqual(result.verbatim.iloc[0], "question: Pourquoi ?")
        with self.assertRaises(ValueError):
            prepare_scenario_data(data, ["question", "human"], ["human"])
        self.assertTrue(
            prepare_scenario_data(data.iloc[:0], ["question"], ["human"]).empty
        )

    def test_build_escapes_braces_and_canonicalizes_gate(self):
        scenario, labels = build_scenario(
            {"scenario_name": "a"}, self.app(), {"current": "Rule {example}"}
        )
        prompt = (scenario["template"] + scenario["response_template"]).format(
            verbatim_text="ENTRY"
        )
        self.assertIn("Rule {example}", prompt)
        self.assertEqual(labels, [0, 1])
        self.assertIn(0, scenario["null_fields_when_primary"])
        self.assertEqual(
            scenario["reasoning_fields_by_vote_field"],
            {"Divergence_Classification": "Divergence_Reasoning"},
        )

    def test_real_runner_keeps_external_gt_separate_and_votes(self):
        app = self.app()
        settings = {
            "scenario_name": "a",
            "n_runs": 2,
            "n_completions": 3,
            "max_tokens": 2345,
        }
        scenario, labels = build_scenario(settings, app, {"current": "Codebook"})
        data = pd.DataFrame({"human": [1], "verbatim": ["TRAIN"]})
        external = pd.DataFrame({"GT": [1], "verbatim": ["EXTERNAL"]})
        calls = []
        result = execute_scenario(
            settings, scenario, labels, app, data, external, ["GT"], calls
        )
        self.assertEqual(len(result), 4)
        self.assertEqual(set(result.split), {"train", "val"})
        self.assertEqual(set(result.run), {1, 2})
        self.assertEqual(len(calls), 12)
        self.assertTrue(all(call["max_tokens"] == 2345 for call in calls))
        self.assertTrue(all(call["usage"]["total_tokens"] == 15 for call in calls))
        self.assertEqual(
            app.llm_client.get_response.call_args.kwargs["temperature"], 0.2
        )
        self.assertNotIn('"GT"', calls[-1]["prompt"])

    def test_validation_only(self):
        app = self.app()
        settings = {"scenario_name": "gt_only"}
        scenario, labels = build_scenario(settings, app, {"current": "Codebook"})
        result = execute_scenario(
            settings,
            scenario,
            labels,
            app,
            pd.DataFrame(columns=["human", "verbatim"]),
            pd.DataFrame({"GT": [1], "verbatim": ["EXTERNAL"]}),
            ["GT"],
            [],
        )
        self.assertEqual(result.split.tolist(), ["val"])

    def test_session_clients_are_nested_and_restored(self):
        outer, inner = object(), object()
        with use_session_clients({"openai": outer}):
            self.assertIs(get_llm_client("openai", {}), outer)
            with self.assertRaises(RuntimeError):
                with use_session_clients({"openai": inner}):
                    self.assertIs(get_llm_client("openai", {}), inner)
                    raise RuntimeError("test")
            self.assertIs(get_llm_client("openai", {}), outer)
            with self.assertRaises(ValueError):
                get_llm_client("anthropic", {})

    def test_refinement_with_consensus_reference_and_exact_prompt_deployment(self):
        app = self.app()
        usage = SimpleNamespace(total_tokens=15, prompt_tokens=10, completion_tokens=5)

        def response(prompt, model, **kwargs):
            if "new_prompt" in kwargs["app_instance"].selected_fields:
                return (
                    json.dumps(
                        {
                            "new_prompt": "Improved codebook\nInput:\n{verbatim_text}",
                            "changes": "Clarified",
                        }
                    ),
                    usage,
                )
            return (
                json.dumps(
                    {
                        "Clarity": 1,
                        "Divergence_Classification": 2,
                        "Divergence_Reasoning": "reason",
                    }
                ),
                usage,
            )

        app.llm_client.get_response.side_effect = response
        settings = {"scenario_name": "refine", "max_iterations": 2, "n_runs": 1}
        scenario, labels = build_scenario(
            settings, app, {"current": "Original codebook"}
        )
        data = pd.DataFrame({"human": [0, 1], "verbatim": ["question A", "question B"]})
        result = execute_scenario(settings, scenario, labels, app, data, None, [], [])
        self.assertEqual(set(result.iteration), {1, 2})
        frozen = freeze_evaluated_scenario(scenario, result, 2)
        self.assertIn("Improved codebook", frozen["template"])
        self.assertEqual(frozen["max_iterations"], 1)
        self.assertFalse(frozen["use_validation_set"])

    def test_bad_configuration_is_rejected_before_calls(self):
        with self.assertRaises(ValueError):
            build_scenario(None, self.app(), {"current": "book"})
        with self.assertRaises(ValueError):
            prepare_scenario_data(pd.DataFrame({"human": [1]}), [], ["human"])

    def test_streamlit_scenario_run_and_metric_controls(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).parent / "fixtures" / "scenario_workflow_app.py"),
            default_timeout=30,
        ).run()
        self.assertFalse(app.exception)
        app.button(key="run_notebook_scenarios").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["notebook_scenario_results"][0]), 6)
        self.assertEqual(len(app.session_state["notebook_scenario_calls"]), 6)
        app.button(key="resume_notebook_scenarios").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["notebook_scenario_calls"]), 6)


if __name__ == "__main__":
    unittest.main()
