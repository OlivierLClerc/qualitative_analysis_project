import contextlib
import io
import json
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
from typing import Any

import pandas as pd

from qualitative_analysis.data_processing import clean_and_normalize, sanitize_dataframe
from qualitative_analysis.metrics.alt_test import run_alt_test_on_results
from qualitative_analysis.metrics.classification import (
    compute_classification_metrics_from_results,
)
from qualitative_analysis.metrics.kappa import (
    compute_cohens_kappa,
    compute_kappa_metrics,
)
from qualitative_analysis.metrics.krippendorff import print_non_inferiority_results
from qualitative_analysis.notebooks_functions import process_general_verbatims
from qualitative_analysis.parsing import parse_llm_response
from qualitative_analysis.prompt_engineering import run_iterative_prompt_improvement
from qualitative_analysis.scenario_runner import (
    _attach_prediction,
    run_reasoning_judge_scenarios,
    run_split_dimension_scenarios,
    run_scenarios,
    select_best_scenario_for_full_dataset,
)


class _SequenceClient:
    def __init__(self, responses):
        self._responses = iter(responses)

    def get_response(self, **_kwargs):
        return next(self._responses), None


class _RecordingSequenceClient(_SequenceClient):
    def __init__(self, responses):
        super().__init__(responses)
        self.prompts = []

    def get_response(self, **kwargs):
        self.prompts.append(kwargs["prompt"])
        return super().get_response(**kwargs)


class NotebookPipelineRegressionTests(unittest.TestCase):
    def test_reasoning_judge_runner_keeps_phase_one_label_free(self) -> None:
        dimension_configs = {
            "Clarity": {
                "response_label_field": "Clarity_Classification",
                "response_reasoning_field": "Clarity_Reasoning",
                "labels": [0, 1],
            },
            "Divergence": {
                "response_label_field": "Divergence_Classification",
                "response_reasoning_field": "Divergence_Reasoning",
                "labels": [0, 1, 2],
            },
            "Elaboration": {
                "response_label_field": "Elaboration_Classification",
                "response_reasoning_field": "Elaboration_Reasoning",
                "labels": [0, 1],
            },
            "Openness": {
                "response_label_field": "Openness_Classification",
                "response_reasoning_field": "Openness_Reasoning",
                "labels": [0, 1, 2],
            },
            "QuestionRestriction": {
                "response_label_field": "QuestionRestriction_Classification",
                "response_reasoning_field": "QuestionRestriction_Reasoning",
                "labels": [0, 1],
            },
            "Relevance": {
                "response_label_field": "Relevance_Classification",
                "response_reasoning_field": "Relevance_Reasoning",
                "labels": [0, 1],
            },
        }
        score_counts = {
            "Clarity": 2,
            "Divergence": 3,
            "Elaboration": 2,
            "Openness": 3,
            "Question_Restriction": 2,
            "Relevance": 2,
        }
        candidate_payload: dict[str, Any] = {
            "Shared_Interpretation": "interpreted question"
        }
        for dimension, count in score_counts.items():
            candidate_payload[dimension] = {
                f"Reasoning_for_score_{score}": f"case {score}"
                for score in range(count)
            }
        judge_payload = {
            "Clarity_Reasoning": "clear",
            "Clarity_Classification": 1,
            "Divergence_Reasoning": "inferred",
            "Divergence_Classification": 1,
            "Elaboration_Reasoning": "definition",
            "Elaboration_Classification": 0,
            "Openness_Reasoning": "convergent",
            "Openness_Classification": 1,
            "QuestionRestriction_Reasoning": "unrestricted",
            "QuestionRestriction_Classification": 1,
            "Relevance_Reasoning": "relevant",
            "Relevance_Classification": 1,
        }
        reasoner = _RecordingSequenceClient([json.dumps(candidate_payload)])
        judge = _RecordingSequenceClient([json.dumps(judge_payload)])
        data = pd.DataFrame(
            [
                {
                    "verbatim": "Text: source\nQuestion: child question",
                    "human_a": 1,
                    "human_b": 1,
                    "human_c": 0,
                }
            ]
        )
        scenario = {
            "prompt_name": "two_stage",
            "candidate_codebook": "Reason only.",
            "judge_prompt": "Judge with this rubric.\n{verbatim_text}",
            "judge_response_template": "Return JSON.",
            "provider_reasoner": "openrouter",
            "model_name_reasoner": "reasoner/model",
            "temperature_reasoner": 0.0,
            "provider_judge": "openrouter",
            "model_name_judge": "judge/model",
            "temperature_judge": 0.0,
        }

        with patch(
            "qualitative_analysis.scenario_runner.get_llm_client",
            side_effect=[reasoner, judge],
        ):
            result = run_reasoning_judge_scenarios(
                scenarios=[scenario],
                data=data,
                dimension_configs=dimension_configs,
                annotation_columns=["human_a", "human_b", "human_c"],
                verbose=False,
            )

        self.assertEqual(result.loc[0, "ModelPrediction"], 1)
        self.assertEqual(result.loc[0, "Divergence_Classification"], 1)
        self.assertEqual(result.loc[0, "Candidate_Divergence_Reasoning_2"], "case 2")
        self.assertNotIn("Classification", reasoner.prompts[0])
        self.assertIn("Candidate reasonings produced", judge.prompts[0])
        self.assertIn("Reasoning_for_score_2", judge.prompts[0])

    def test_split_dimension_runner_reuses_interpretation_and_gates_on_clarity(
        self,
    ) -> None:
        dimension_configs = {
            "Clarity": {
                "response_label_field": "Clarity_Classification",
                "response_reasoning_field": "Clarity_Reasoning",
                "labels": [0, 1],
            },
            "Divergence": {
                "response_label_field": "Divergence_Classification",
                "response_reasoning_field": "Divergence_Reasoning",
                "labels": [0, 1, 2],
            },
            "Elaboration": {
                "response_label_field": "Elaboration_Classification",
                "response_reasoning_field": "Elaboration_Reasoning",
                "labels": [0, 1],
            },
            "Openness": {
                "response_label_field": "Openness_Classification",
                "response_reasoning_field": "Openness_Reasoning",
                "labels": [0, 1, 2],
            },
            "QuestionRestriction": {
                "response_label_field": "QuestionRestriction_Classification",
                "response_reasoning_field": "QuestionRestriction_Reasoning",
                "labels": [0, 1],
            },
            "Relevance": {
                "response_label_field": "Relevance_Classification",
                "response_reasoning_field": "Relevance_Reasoning",
                "labels": [0, 1],
            },
        }
        dimension_prompts = {
            name: f"{name} rubric {{verbatim_text}}" for name in dimension_configs
        }
        response_templates = {name: '{{"result": 1}}' for name in dimension_configs}
        scenario = {
            "prompt_name": "split",
            "provider_interpreter": "openrouter",
            "model_name_interpreter": "interpreter-model",
            "temperature_interpreter": 0,
            "provider_dimensions": "openrouter",
            "model_name_dimensions": "dimension-model",
            "temperature_dimensions": 0,
            "interpreter_prompt": "Interpret {verbatim_text}",
            "interpreter_response_template": '{{"ambiguous": 0}}',
            "dimension_prompts": dimension_prompts,
            "dimension_response_templates": response_templates,
            "subsample_size": -1,
            "use_validation_set": False,
            "evaluate_external_validation": True,
            "n_interpretation_completions": 1,
            "n_completions": 1,
        }
        train = pd.DataFrame(
            {
                "verbatim": ["clear train", "unclear train"],
                "human": [1, 0],
            },
            index=["t1", "t2"],
        )
        validation = pd.DataFrame(
            {"verbatim": ["clear validation"], "GT": [1]},
            index=["v1"],
        )
        observed_dimension_payloads = []

        def fake_process_general_verbatims(**kwargs):
            label_field = kwargs["label_field"]
            payload = kwargs["verbatims_subset"][0]
            if label_field == "Interpretation_Ambiguous":
                row = {
                    "Verbatim": payload,
                    "Label": 0,
                    "Interpreted_Question": f"interpreted {payload}",
                    "Interpretation_Reasoning": "shared reasoning",
                    "Interpretation_Ambiguous": 0,
                    "Alternative_Interpretation": None,
                }
            else:
                observed_dimension_payloads.append(payload)
                self.assertIn("Shared interpretation", payload)
                if label_field == "Clarity_Classification":
                    label = 0 if "unclear train" in payload else 1
                elif label_field == "Divergence_Classification":
                    label = 2
                else:
                    label = 1
                reasoning_field = kwargs["reasoning_fields_by_vote_field"][label_field]
                row = {
                    "Verbatim": payload,
                    "Label": label,
                    label_field: label,
                    reasoning_field: f"reasoning for {label_field}",
                }
            return (
                pd.DataFrame([row]),
                [],
                {"total_tokens_used": 10, "total_cost": 0.01},
            )

        with (
            patch(
                "qualitative_analysis.scenario_runner.get_llm_client",
                return_value=object(),
            ) as get_client,
            patch(
                "qualitative_analysis.scenario_runner.process_general_verbatims",
                side_effect=fake_process_general_verbatims,
            ) as process_step,
        ):
            result = run_split_dimension_scenarios(
                scenarios=[scenario],
                data=train,
                dimension_configs=dimension_configs,
                annotation_columns=["human"],
                n_runs=1,
                verbose=False,
                external_validation_data=validation,
                external_validation_annotation_columns=["GT"],
            )

        self.assertEqual(len(result), 3)
        self.assertEqual(get_client.call_count, 2)
        self.assertEqual(process_step.call_count, 16)
        self.assertEqual(
            sorted(result["sample_id"].tolist()),
            ["train:t1", "train:t2", "val:v1"],
        )
        unclear = result.loc[result["sample_id"] == "train:t2"].iloc[0]
        self.assertEqual(unclear["Clarity_Classification"], 0)
        self.assertTrue(pd.isna(unclear["Divergence_Classification"]))
        self.assertEqual(unclear["dimension_calls"], 1)
        self.assertEqual(unclear["total_tokens"], 20)
        clear = result.loc[result["sample_id"] == "train:t1"].iloc[0]
        self.assertEqual(clear["Divergence_Classification"], 2)
        self.assertEqual(clear["dimension_calls"], 6)
        self.assertEqual(clear["total_tokens"], 70)
        held_out = result.loc[result["sample_id"] == "val:v1"].iloc[0]
        self.assertEqual(held_out["GT"], 1)
        self.assertEqual(len(observed_dimension_payloads), 13)
        self.assertEqual(result["prompt_template"].notna().sum(), 1)

    def test_prompt_refinement_retains_each_actual_prompt(self) -> None:
        train_data = pd.DataFrame(
            {
                "verbatim": ["train zero", "train one"],
                "human_a": [0, 1],
                "human_b": [0, 1],
                "human_c": [0, 1],
            }
        )
        val_data = pd.DataFrame(
            {
                "verbatim": ["val zero", "val one"],
                "human_a": [0, 1],
                "human_b": [0, 1],
                "human_c": [0, 1],
            }
        )
        scenario = {
            "provider_llm1": "openai",
            "model_name_llm1": "model-1",
            "temperature_llm1": 0,
            "provider_llm2": "openai",
            "model_name_llm2": "model-2",
            "temperature_llm2": 0,
            "prompt_name": "refinement",
            "max_iterations": 3,
            "n_completions": 1,
            "template": "initial {verbatim_text}",
            "prefix": "Classification",
            "label_type": "int",
            "json_output": False,
            "selected_fields": ["Classification"],
        }

        observed_valid_labels = []

        def fake_process_general_verbatims(**kwargs):
            observed_valid_labels.append(kwargs.get("valid_labels"))
            verbatims = kwargs["verbatims_subset"]
            prompt = kwargs["prompt_template"]
            is_validation = verbatims[0].startswith("val")
            predictions = (
                [0, 1]
                if is_validation and prompt == "refined 2 {verbatim_text}"
                else [1, 0]
            )
            return (
                pd.DataFrame({"Verbatim": verbatims, "Label": predictions}),
                [],
                {"total_tokens_used": 0, "total_cost": 0.0},
            )

        with (
            patch(
                "qualitative_analysis.prompt_engineering.get_llm_client",
                return_value=object(),
            ),
            patch(
                "qualitative_analysis.prompt_engineering.process_general_verbatims",
                side_effect=fake_process_general_verbatims,
            ),
            patch(
                "qualitative_analysis.prompt_engineering.call_llm2_for_improvement",
                side_effect=[
                    {
                        "new_prompt": "refined 2 {verbatim_text}",
                        "changes": "second prompt",
                    },
                    {
                        "new_prompt": "refined 3 {verbatim_text}",
                        "changes": "third prompt",
                    },
                ],
            ),
        ):
            best_prompt, best_accuracy, iteration_rows = (
                run_iterative_prompt_improvement(
                    scenario=scenario,
                    train_data=train_data,
                    val_data=val_data,
                    annotation_columns=["human_a", "human_b", "human_c"],
                    labels=[0, 1],
                    alt_test=False,
                    verbose=False,
                )
            )

        self.assertEqual(
            [row["prompt_template"] for row in iteration_rows],
            [
                "initial {verbatim_text}",
                "refined 2 {verbatim_text}",
                "refined 3 {verbatim_text}",
            ],
        )
        self.assertEqual(
            [row["evaluated_prompt"] for row in iteration_rows],
            [row["prompt_template"] for row in iteration_rows],
        )
        self.assertEqual(
            [row["is_best_iteration"] for row in iteration_rows],
            [False, True, False],
        )
        self.assertEqual(best_prompt, "refined 2 {verbatim_text}")
        self.assertEqual(best_accuracy, 1.0)
        self.assertTrue(all(labels == [0, 1] for labels in observed_valid_labels))

    def test_run_scenarios_re_evaluates_only_actual_iteration_prompts(self) -> None:
        scenario = {
            "prompt_name": "refinement",
            "template": "original {verbatim_text}",
            "max_iterations": 4,
            "use_validation_set": False,
        }
        iteration_rows = [
            {
                "iteration": 1,
                "prompt_template": "prompt one {verbatim_text}",
                "evaluated_prompt": "prompt one full {verbatim_text}",
                "is_best_iteration": False,
            },
            {
                "iteration": 2,
                "prompt_template": "prompt two {verbatim_text}",
                "evaluated_prompt": "prompt two full {verbatim_text}",
                "is_best_iteration": True,
            },
        ]

        def fake_evaluation(**kwargs):
            iteration = kwargs["prompt_iteration"]
            return [
                {
                    "sample_id": 0,
                    "split": "train",
                    "verbatim": "example",
                    "iteration": iteration,
                    "ModelPrediction": 0,
                    "human_a": 0,
                    "human_b": 0,
                    "human_c": 0,
                }
            ]

        with (
            patch(
                "qualitative_analysis.scenario_runner.process_scenario",
                return_value=(
                    iteration_rows,
                    {
                        "best_prompt": "prompt two full {verbatim_text}",
                        "best_accuracy": 1.0,
                        "best_iteration": 2,
                    },
                ),
            ),
            patch(
                "qualitative_analysis.scenario_runner.process_scenario_with_final_prompt",
                side_effect=fake_evaluation,
            ) as evaluate_prompt,
        ):
            result = run_scenarios(
                scenarios=[scenario],
                data=pd.DataFrame({"verbatim": ["example"]}),
                annotation_columns=["human_a", "human_b", "human_c"],
                labels=[0, 1],
                n_runs=2,
                verbose=False,
            )

        self.assertEqual(
            [call.kwargs["final_prompt"] for call in evaluate_prompt.call_args_list],
            [
                "prompt one full {verbatim_text}",
                "prompt one full {verbatim_text}",
                "prompt two full {verbatim_text}",
                "prompt two full {verbatim_text}",
            ],
        )
        self.assertEqual(sorted(result["prompt_iteration"].unique()), [1, 2])
        self.assertEqual(result["total_iterations"].unique().tolist(), [2])
        self.assertFalse(
            result.loc[result["prompt_iteration"] == 1, "is_best_iteration"].any()
        )
        self.assertTrue(
            result.loc[result["prompt_iteration"] == 2, "is_best_iteration"].all()
        )
        stored_prompts = result.dropna(subset=["prompt_template"])
        self.assertEqual(len(stored_prompts), 2)
        self.assertEqual(
            stored_prompts.sort_values("prompt_iteration")["prompt_template"].tolist(),
            ["prompt one {verbatim_text}", "prompt two {verbatim_text}"],
        )

    def test_run_scenarios_annotates_external_validation_separately(self) -> None:
        scenario = {
            "prompt_name": "fixed",
            "template": "prompt {verbatim_text}",
            "max_iterations": 1,
            "use_validation_set": True,
        }
        train = pd.DataFrame({"verbatim": ["train row"], "human_a": [1]}, index=["t1"])
        validation = pd.DataFrame(
            {"verbatim": ["validation row"], "GT": [1]}, index=["v1"]
        )

        def fake_evaluation(**kwargs):
            source = kwargs["data"]
            annotation_columns = kwargs["annotation_columns"]
            index = source.index[0]
            row = {
                "sample_id": index,
                "split": "train",
                "verbatim": source.iloc[0]["verbatim"],
                "iteration": 1,
                "ModelPrediction": 1,
            }
            for column in annotation_columns:
                row[column] = source.iloc[0][column]
            self.assertFalse(kwargs["scenario"]["use_validation_set"])
            return [row]

        with patch(
            "qualitative_analysis.scenario_runner.process_scenario_raw",
            side_effect=fake_evaluation,
        ) as evaluate:
            result = run_scenarios(
                scenarios=[scenario],
                data=train,
                annotation_columns=["human_a"],
                labels=[0, 1],
                n_runs=1,
                verbose=False,
                external_validation_data=validation,
                external_validation_annotation_columns=["GT"],
            )

        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(result["split"].tolist(), ["train", "val"])
        self.assertEqual(result["sample_id"].tolist(), ["train:t1", "val:v1"])
        self.assertTrue(pd.isna(result.loc[0, "GT"]))
        self.assertEqual(result.loc[1, "GT"], 1)

    def test_each_refined_prompt_is_evaluated_on_external_validation(self) -> None:
        scenario = {
            "prompt_name": "refined",
            "template": "original {verbatim_text}",
            "max_iterations": 2,
            "use_validation_set": False,
        }
        iteration_rows = [
            {
                "iteration": 1,
                "prompt_template": "one {verbatim_text}",
                "evaluated_prompt": "one full {verbatim_text}",
                "is_best_iteration": False,
            },
            {
                "iteration": 2,
                "prompt_template": "two {verbatim_text}",
                "evaluated_prompt": "two full {verbatim_text}",
                "is_best_iteration": True,
            },
        ]
        train = pd.DataFrame(
            {
                "verbatim": ["train row"],
                "human_a": [1],
                "human_b": [1],
                "human_c": [1],
            },
            index=["t1"],
        )
        validation = pd.DataFrame(
            {"verbatim": ["validation row"], "GT": [1]}, index=["v1"]
        )

        def fake_evaluation(**kwargs):
            source = kwargs["data"]
            annotation_columns = kwargs["annotation_columns"]
            row = {
                "sample_id": source.index[0],
                "split": "train",
                "verbatim": source.iloc[0]["verbatim"],
                "iteration": kwargs["prompt_iteration"],
                "ModelPrediction": 1,
            }
            for column in annotation_columns:
                row[column] = source.iloc[0][column]
            return [row]

        with (
            patch(
                "qualitative_analysis.scenario_runner.process_scenario",
                return_value=(
                    iteration_rows,
                    {
                        "best_prompt": "two full {verbatim_text}",
                        "best_accuracy": 1.0,
                        "best_iteration": 2,
                    },
                ),
            ),
            patch(
                "qualitative_analysis.scenario_runner.process_scenario_with_final_prompt",
                side_effect=fake_evaluation,
            ) as evaluate,
        ):
            result = run_scenarios(
                scenarios=[scenario],
                data=train,
                annotation_columns=["human_a", "human_b", "human_c"],
                refinement_annotation_columns=[
                    "human_a",
                    "human_b",
                    "human_c",
                ],
                labels=[0, 1],
                n_runs=1,
                verbose=False,
                external_validation_data=validation,
                external_validation_annotation_columns=["GT"],
            )

        self.assertEqual(evaluate.call_count, 4)
        self.assertEqual(
            result.groupby(["prompt_iteration", "split"]).size().to_dict(),
            {(1, "train"): 1, (1, "val"): 1, (2, "train"): 1, (2, "val"): 1},
        )
        self.assertEqual(result.loc[result["split"] == "val", "GT"].tolist(), [1, 1])

    def test_full_dataset_selection_uses_the_winning_refined_prompt(self) -> None:
        scenarios = [
            {
                "prompt_name": "candidate",
                "template": "original {verbatim_text}",
                "response_template": "Return JSON",
                "json_output": True,
                "max_iterations": 3,
                "use_validation_set": True,
            }
        ]
        detailed_results = pd.DataFrame(
            {
                "prompt_name": ["candidate", "candidate"],
                "iteration": [1, 2],
                "prompt_iteration": [1, 2],
                "prompt_template": [
                    "original {verbatim_text}",
                    "refined {verbatim_text}",
                ],
            }
        )
        kappa_df = pd.DataFrame(
            [
                {
                    "prompt_name": "candidate",
                    "iteration": 1,
                    "run": "aggregated",
                    "kappa_GT_val": 0.4,
                    "kappa_GT_train": 0.8,
                },
                {
                    "prompt_name": "candidate",
                    "iteration": 2,
                    "run": "aggregated",
                    "kappa_GT_val": 0.7,
                    "kappa_GT_train": 0.75,
                },
            ]
        )

        selected, selection = select_best_scenario_for_full_dataset(
            scenarios=scenarios,
            detailed_results_df=detailed_results,
            kappa_df=kappa_df,
        )

        self.assertEqual(selected["template"], "refined {verbatim_text}")
        self.assertEqual(selected["max_iterations"], 1)
        self.assertFalse(selected["use_validation_set"])
        self.assertEqual(selected["subsample_size"], -1)
        self.assertEqual(selection["iteration"], 2)
        self.assertEqual(selection["score_column"], "kappa_GT_val")
        self.assertTrue(selection["used_stored_prompt"])

    def test_parser_validates_the_configured_classification_field(self) -> None:
        parsed = parse_llm_response(
            '{"Classification": "2", "Reasoning": "ok"}',
            label_field="Classification",
            valid_labels=[0, 1, 2],
        )
        self.assertEqual(parsed["Classification"], 2)

        with contextlib.redirect_stdout(io.StringIO()):
            invalid = parse_llm_response(
                '{"Classification": 3}',
                selected_fields=["Classification"],
                label_field="Classification",
                valid_labels=[0, 1, 2],
            )
        self.assertEqual(invalid, {"Classification": None})

    def test_majority_vote_controls_prediction_and_auxiliary_fields(self) -> None:
        client = _SequenceClient(
            [
                '{"Classification": 0, "Reasoning": "winner one"}',
                '{"Classification": 0, "Reasoning": "winner two"}',
                '{"Classification": 1, "Reasoning": "losing completion"}',
            ]
        )

        result, _, _ = process_general_verbatims(
            verbatims_subset=["example"],
            llm_client=client,
            model_name="gpt-4o",
            prompt_template="{verbatim_text}",
            label_field="Classification",
            json_output=True,
            selected_fields=["Classification", "Reasoning"],
            valid_labels=[0, 1],
            n_completions=3,
        )

        self.assertEqual(result.loc[0, "Label"], 0)
        self.assertEqual(result.loc[0, "Classification"], 0)
        self.assertEqual(result.loc[0, "Reasoning"], "winner one")

        raw_row: dict[str, Any] = {}
        _attach_prediction(
            raw_row,
            result,
            verbatim="example",
            selected_fields=["Classification", "Reasoning"],
            labels=[0, 1],
            sample_id=7,
            split="train",
        )
        self.assertEqual(raw_row["ModelPrediction"], 0)
        self.assertEqual(raw_row["Classification"], 0)
        self.assertEqual(raw_row["Reasoning"], "winner one")

        duplicate_predictions = pd.DataFrame(
            {"Verbatim": ["same", "same"], "Label": [0, 1]}
        )
        second_raw_row: dict[str, Any] = {}
        _attach_prediction(
            second_raw_row,
            duplicate_predictions,
            verbatim="same",
            selected_fields=["Classification"],
            labels=[0, 1],
            sample_id=8,
            split="train",
            prediction_position=1,
        )
        self.assertEqual(second_raw_row["ModelPrediction"], 1)

    def test_majority_vote_can_consolidate_each_structured_label(self) -> None:
        client = _SequenceClient(
            [
                '{"Clarity": 1, "Divergence": 0, "Reasoning": "first", '
                '"DivergenceReasoning": "zero reasoning"}',
                '{"Clarity": 1, "Divergence": 1, "Reasoning": "second", '
                '"DivergenceReasoning": "winning reasoning"}',
                '{"Clarity": 0, "Divergence": 1, "Reasoning": "third", '
                '"DivergenceReasoning": "another winning reasoning"}',
            ]
        )

        result, _, _ = process_general_verbatims(
            verbatims_subset=["example"],
            llm_client=client,
            model_name="gpt-4o",
            prompt_template="{verbatim_text}",
            label_field="Clarity",
            json_output=True,
            selected_fields=[
                "Clarity",
                "Divergence",
                "Reasoning",
                "DivergenceReasoning",
            ],
            valid_labels=[0, 1],
            n_completions=3,
            majority_vote_fields=["Clarity", "Divergence"],
            field_valid_labels={
                "Clarity": [0, 1],
                "Divergence": [0, 1, 2],
            },
            reasoning_fields_by_vote_field={"Divergence": "DivergenceReasoning"},
        )

        self.assertEqual(result.loc[0, "Label"], 1)
        self.assertEqual(result.loc[0, "Clarity"], 1)
        self.assertEqual(result.loc[0, "Divergence"], 1)
        self.assertEqual(result.loc[0, "Reasoning"], "first")
        self.assertEqual(result.loc[0, "DivergenceReasoning"], "winning reasoning")

    def test_primary_gate_nulls_secondary_consensus_fields(self) -> None:
        client = _SequenceClient(
            [
                '{"Clarity": 0, "Divergence": null, ' '"DivergenceReasoning": null}',
                '{"Clarity": 0, "Divergence": 1, '
                '"DivergenceReasoning": "invalid when unclear"}',
                '{"Clarity": 1, "Divergence": 1, '
                '"DivergenceReasoning": "clear completion"}',
            ]
        )

        result, _, _ = process_general_verbatims(
            verbatims_subset=["example"],
            llm_client=client,
            model_name="gpt-4o",
            prompt_template="{verbatim_text}",
            label_field="Clarity",
            json_output=True,
            selected_fields=["Clarity", "Divergence", "DivergenceReasoning"],
            valid_labels=[0, 1],
            n_completions=3,
            majority_vote_fields=["Clarity", "Divergence"],
            field_valid_labels={
                "Clarity": [0, 1],
                "Divergence": [0, 1, 2],
            },
            reasoning_fields_by_vote_field={"Divergence": "DivergenceReasoning"},
            null_fields_when_primary={0: ["Divergence", "DivergenceReasoning"]},
        )

        self.assertEqual(result.loc[0, "Clarity"], 0)
        self.assertIsNone(result.loc[0, "Divergence"])
        self.assertIsNone(result.loc[0, "DivergenceReasoning"])

    def test_refinement_uses_primary_panels_but_re_evaluates_all_rows(self) -> None:
        scenario = {
            "prompt_name": "refinement",
            "template": "original {verbatim_text}",
            "max_iterations": 2,
            "use_validation_set": False,
        }
        data = pd.DataFrame(
            {
                "verbatim": ["complete", "missing primary"],
                "primary_a": [1, 0],
                "primary_b": [1, None],
                "primary_c": [1, 1],
                "secondary_a": [2, None],
            }
        )
        iteration_rows = [
            {
                "iteration": 1,
                "prompt_template": "prompt {verbatim_text}",
                "evaluated_prompt": "prompt {verbatim_text}",
                "is_best_iteration": True,
            }
        ]

        def fake_evaluation(**kwargs):
            return [
                {
                    "sample_id": index,
                    "split": "train",
                    "verbatim": row["verbatim"],
                    "iteration": 1,
                    "ModelPrediction": 1,
                }
                for index, row in kwargs["data"].iterrows()
            ]

        with (
            patch(
                "qualitative_analysis.scenario_runner.process_scenario",
                return_value=(
                    iteration_rows,
                    {
                        "best_prompt": "prompt {verbatim_text}",
                        "best_accuracy": 1.0,
                        "best_iteration": 1,
                    },
                ),
            ) as refine,
            patch(
                "qualitative_analysis.scenario_runner.process_scenario_with_final_prompt",
                side_effect=fake_evaluation,
            ) as evaluate,
        ):
            result = run_scenarios(
                scenarios=[scenario],
                data=data,
                annotation_columns=[
                    "primary_a",
                    "primary_b",
                    "primary_c",
                    "secondary_a",
                ],
                refinement_annotation_columns=[
                    "primary_a",
                    "primary_b",
                    "primary_c",
                ],
                labels=[0, 1],
                n_runs=1,
                verbose=False,
            )

        refinement_data = refine.call_args.kwargs["labeled_data"]
        self.assertEqual(refinement_data["verbatim"].tolist(), ["complete"])
        self.assertEqual(
            refine.call_args.kwargs["annotation_columns"],
            ["primary_a", "primary_b", "primary_c"],
        )
        self.assertEqual(len(evaluate.call_args.kwargs["data"]), 2)
        self.assertEqual(len(result), 2)

    def test_request_failure_preserves_two_agreeing_completions_and_cost(self) -> None:
        usage = SimpleNamespace(total_tokens=10)
        client = Mock()
        client.get_response.side_effect = [
            ('{"Classification": 1, "Reasoning": "first"}', usage),
            ConnectionError("connection interrupted"),
            ('{"Classification": 1, "Reasoning": "third"}', usage),
        ]
        with contextlib.redirect_stdout(io.StringIO()), patch(
            "qualitative_analysis.notebooks_functions.openai_api_calculate_cost",
            return_value=0.1,
        ):
            result, _, totals = process_general_verbatims(
                ["example"],
                client,
                "model",
                "{verbatim_text}",
                label_field="Classification",
                json_output=True,
                selected_fields=["Classification", "Reasoning"],
                valid_labels=[0, 1],
                n_completions=3,
            )
        self.assertEqual(client.get_response.call_count, 3)
        self.assertEqual(result.loc[0, "Label"], 1)
        self.assertEqual(result.loc[0, "Reasoning"], "first")
        self.assertEqual(result.loc[0, "n_completions_valid"], 2)
        self.assertIn("connection interrupted", result.loc[0, "completion_errors"])
        self.assertEqual(totals["total_tokens_used"], 20)
        self.assertAlmostEqual(totals["total_cost"], 0.2)

    def test_failed_completion_does_not_break_a_two_vote_tie_arbitrarily(self) -> None:
        client = Mock()
        client.get_response.side_effect = [
            ('{"Classification": 0}', None),
            ConnectionError("connection interrupted"),
            ('{"Classification": 1}', None),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            result, _, _ = process_general_verbatims(
                ["example"],
                client,
                "model",
                "{verbatim_text}",
                label_field="Classification",
                json_output=True,
                selected_fields=["Classification"],
                valid_labels=[0, 1],
                n_completions=3,
            )
        self.assertTrue(pd.isna(result.loc[0, "Label"]))
        self.assertTrue(pd.isna(result.loc[0, "Classification"]))
        self.assertIn("No majority", result.loc[0, "Error"])
        self.assertEqual(json.loads(result.loc[0, "completion_labels"]), [0, 1])

    def test_error_row_is_exportable_and_later_items_are_still_processed(self) -> None:
        client = Mock()
        client.get_response.side_effect = [
            ConnectionError("connection interrupted"),
            ('{"Classification": 0, "Reasoning": "available"}', None),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            result, _, _ = process_general_verbatims(
                ["failed", "available"],
                client,
                "model",
                "{verbatim_text}",
                label_field="Classification",
                json_output=True,
                selected_fields=["Classification", "Reasoning"],
                valid_labels=[0, 1],
            )
        raw_rows = []
        for position, verbatim in enumerate(["failed", "available"]):
            row: dict[str, Any] = {}
            _attach_prediction(
                row,
                result,
                verbatim=verbatim,
                selected_fields=["Classification", "Reasoning"],
                labels=[0, 1],
                sample_id=position,
                split="val",
                prediction_position=position,
            )
            raw_rows.append(row)
        self.assertIsNone(raw_rows[0]["ModelPrediction"])
        self.assertIn("connection interrupted", raw_rows[0]["Error"])
        self.assertIsNone(raw_rows[0]["Classification"])
        self.assertEqual(raw_rows[1]["ModelPrediction"], 0)
        saved = io.StringIO()
        pd.DataFrame(raw_rows).to_csv(saved, index=False)
        loaded = pd.read_csv(io.StringIO(saved.getvalue()))
        self.assertEqual(len(loaded), 2)
        self.assertTrue(pd.isna(loaded.loc[0, "ModelPrediction"]))

    def test_missing_or_out_of_range_predictions_are_not_fabricated(self) -> None:
        with self.assertRaisesRegex(ValueError, "No model prediction"):
            _attach_prediction(
                {},
                pd.DataFrame({"Verbatim": [], "Label": []}),
                verbatim="missing",
                selected_fields=["Classification"],
                labels=[0, 1],
                sample_id=1,
                split="train",
            )

        with self.assertRaisesRegex(ValueError, "outside the configured labels"):
            _attach_prediction(
                {},
                pd.DataFrame({"Verbatim": ["example"], "Label": [2]}),
                verbatim="example",
                selected_fields=["Classification"],
                labels=[0, 1],
                sample_id=1,
                split="train",
            )

    def test_text_cleaning_preserves_missing_values(self) -> None:
        cleaned = clean_and_normalize(
            pd.Series(["  café  ", None, float("nan"), pd.NA], dtype="object")
        )
        self.assertEqual(cleaned.iloc[0], "cafe")
        self.assertIsNone(cleaned.iloc[1])
        self.assertTrue(pd.isna(cleaned.iloc[2]))
        self.assertTrue(pd.isna(cleaned.iloc[3]))

        sanitized = sanitize_dataframe(
            pd.DataFrame({"text": ["first\r\nsecond", None], "number": [1, 2]})
        )
        self.assertEqual(sanitized.loc[0, "text"], "first  second")
        self.assertTrue(pd.isna(sanitized.loc[1, "text"]))
        self.assertEqual(sanitized["number"].tolist(), [1, 2])

    def test_repeated_alt_runs_keep_p_values_separate(self) -> None:
        rows = []
        model = [0, 0, 1, 1, 0, 1, 0, 1]
        human_a = [0, 0, 1, 1, 0, 1, 1, 1]
        human_b = [0, 1, 1, 1, 0, 1, 0, 1]
        human_c = [0, 0, 1, 0, 0, 1, 0, 1]
        for run in (1, 2, 3):
            for prediction, rater_a, rater_b, rater_c in zip(
                model, human_a, human_b, human_c
            ):
                rows.append(
                    {
                        "prompt_name": "prompt",
                        "iteration": 1,
                        "run": run,
                        "split": "train",
                        "ModelPrediction": prediction,
                        "rater_a": rater_a,
                        "rater_b": rater_b,
                        "rater_c": rater_c,
                    }
                )

        result = run_alt_test_on_results(
            pd.DataFrame(rows),
            annotation_columns=["rater_a", "rater_b", "rater_c"],
            labels=[0, 1],
            epsilon=0.2,
            verbose=False,
            show_runs=True,
        )

        aggregated = result[result["run"] == "aggregated"].iloc[0]
        self.assertEqual(len(aggregated["p_values_train_by_run"]), 3)
        self.assertIn("p-values are not combined", aggregated["aggregation_method"])
        self.assertIn("pass_rate_train", aggregated.index)
        self.assertIn("all_runs_passed_alt_test_train", aggregated.index)
        self.assertTrue(pd.isna(aggregated["passed_alt_test_train"]))

    def test_non_inferiority_per_run_output_uses_existing_keys(self) -> None:
        result = {
            "prompt": {
                "aggregated_metrics": {
                    "alpha_human_trios_mean": 0.6,
                    "alpha_human_trios_std": 0.01,
                    "alpha_model_trios_mean": 0.61,
                    "alpha_model_trios_std": 0.02,
                    "difference_mean": 0.01,
                    "difference_std": 0.01,
                    "confidence_level": 90.0,
                    "ci_lower_mean": -0.01,
                    "ci_upper_mean": 0.03,
                    "n_non_inferior": 1,
                    "n_runs": 1,
                    "non_inferiority_margin": -0.05,
                },
                "run_results": [
                    {
                        "run": 1,
                        "alpha_human_groups": 0.6,
                        "alpha_model_groups": 0.61,
                        "difference": 0.01,
                        "ci_lower": -0.01,
                        "ci_upper": 0.03,
                        "non_inferiority_demonstrated": True,
                        "non_inferiority_margin": -0.05,
                    }
                ],
            }
        }

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            print_non_inferiority_results(result, show_per_run=True)
        self.assertIn("Human groups", output.getvalue())
        self.assertIn("Model groups", output.getvalue())

    def test_kappa_aggregate_is_mean_of_runs_not_pooled_kappa(self) -> None:
        ground_truth = [0, 0, 0, 0, 1, 1]
        predictions_by_run = [
            [0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 0],
        ]
        rows = []
        for run, predictions in enumerate(predictions_by_run, start=1):
            for expected, prediction in zip(ground_truth, predictions):
                rows.append(
                    {
                        "prompt_name": "prompt",
                        "iteration": 1,
                        "run": run,
                        "split": "train",
                        "ModelPrediction": prediction,
                        "human_a": expected,
                        "human_b": expected,
                        "human_c": expected,
                    }
                )

        summary, _ = compute_kappa_metrics(
            pd.DataFrame(rows),
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=True,
        )
        per_run = summary[summary["run"] != "aggregated"]
        aggregated = summary[summary["run"] == "aggregated"].iloc[0]
        pooled_kappa = compute_cohens_kappa(
            ground_truth + ground_truth,
            predictions_by_run[0] + predictions_by_run[1],
            labels=[0, 1],
        )

        self.assertAlmostEqual(
            aggregated["kappa_GT_train"], per_run["kappa_GT_train"].mean()
        )
        self.assertAlmostEqual(
            aggregated["kappa_GT_train_std"],
            per_run["kappa_GT_train"].std(ddof=0),
        )
        self.assertNotAlmostEqual(aggregated["kappa_GT_train"], pooled_kappa)
        self.assertEqual(aggregated["N_train"], len(ground_truth))
        self.assertEqual(aggregated["aggregation_method"], "mean_and_std_over_runs")

        aggregate_only, _ = compute_kappa_metrics(
            pd.DataFrame(rows),
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=False,
        )
        self.assertEqual(aggregate_only["run"].tolist(), ["aggregated"])
        self.assertAlmostEqual(
            aggregate_only.iloc[0]["kappa_GT_train"],
            aggregated["kappa_GT_train"],
        )

    def test_classification_aggregate_is_mean_and_std_over_runs(self) -> None:
        ground_truth = [0, 0, 0, 0, 1, 1]
        predictions_by_run = [
            [0, 0, 0, 0, 0, 1],
            [1, 1, 1, 1, 0, 0],
        ]
        rows = []
        for run, predictions in enumerate(predictions_by_run, start=1):
            for expected, prediction in zip(ground_truth, predictions):
                rows.append(
                    {
                        "prompt_name": "prompt",
                        "iteration": 1,
                        "run": run,
                        "split": "train",
                        "ModelPrediction": prediction,
                        "human_a": expected,
                        "human_b": expected,
                        "human_c": expected,
                    }
                )

        summary = compute_classification_metrics_from_results(
            pd.DataFrame(rows),
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=True,
        )
        per_run = summary[summary["run"] != "aggregated"]
        aggregated = summary[summary["run"] == "aggregated"].iloc[0]

        self.assertAlmostEqual(
            aggregated["global_accuracy_train"],
            per_run["global_accuracy_train"].mean(),
        )
        self.assertAlmostEqual(
            aggregated["global_accuracy_train_std"],
            per_run["global_accuracy_train"].std(ddof=0),
        )
        self.assertEqual(aggregated["N_train"], len(ground_truth))
        self.assertEqual(aggregated["aggregation_method"], "mean_and_std_over_runs")

    def test_external_validation_uses_consensus_ground_truth_column(self) -> None:
        rows = [
            {
                "prompt_name": "prompt",
                "iteration": 1,
                "run": 1,
                "split": "train",
                "ModelPrediction": 0,
                "human_a": 0,
                "human_b": 0,
                "human_c": 1,
                "GroundTruth": None,
            },
            {
                "prompt_name": "prompt",
                "iteration": 1,
                "run": 1,
                "split": "train",
                "ModelPrediction": 1,
                "human_a": 1,
                "human_b": 1,
                "human_c": 0,
                "GroundTruth": None,
            },
            {
                "prompt_name": "prompt",
                "iteration": 1,
                "run": 1,
                "split": "val",
                "ModelPrediction": 0,
                "human_a": None,
                "human_b": None,
                "human_c": None,
                "GroundTruth": 0,
            },
            {
                "prompt_name": "prompt",
                "iteration": 1,
                "run": 1,
                "split": "val",
                "ModelPrediction": 0,
                "human_a": None,
                "human_b": None,
                "human_c": None,
                "GroundTruth": 1,
            },
        ]
        detailed = pd.DataFrame(rows)

        classification = compute_classification_metrics_from_results(
            detailed,
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=True,
            validation_ground_truth_column="GroundTruth",
        )
        run_row = classification[classification["run"] == 1].iloc[0]
        self.assertEqual(run_row["N_train"], 2)
        self.assertEqual(run_row["N_val"], 2)
        self.assertEqual(run_row["global_accuracy_train"], 1.0)
        self.assertEqual(run_row["global_accuracy_val"], 0.5)

        kappa, _ = compute_kappa_metrics(
            detailed,
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=True,
            validation_ground_truth_column="GroundTruth",
        )
        kappa_run_row = kappa[kappa["run"] == 1].iloc[0]
        self.assertEqual(kappa_run_row["accuracy_GT_train"], 1.0)
        self.assertEqual(kappa_run_row["accuracy_GT_val"], 0.5)
        self.assertNotIn("mean_human_human_agreement_val", kappa.columns)


if __name__ == "__main__":
    unittest.main()
