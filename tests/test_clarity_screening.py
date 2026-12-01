from itertools import product
from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import pandas as pd

from qualitative_analysis.clarity_screening import (
    build_screening_prompt,
    compute_screening_metrics,
    derive_screening_policies,
    load_screening_run,
    parse_screening_response,
    prepare_clarity_data,
    run_screening_experiment,
)


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def get_response(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, BaseException):
            raise response
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return response, usage


def response(flag):
    return json.dumps(
        {
            "Reasoning": "Evidence from the child's wording.",
            "ReviewFlag": flag,
            "InterpretedQuestion": "A precise question?",
        }
    )


class ClarityScreeningTests(unittest.TestCase):
    @contextmanager
    def temporary_directory(self):
        # Keep generated checkpoints inside the explicitly writable workspace.
        # Avoid Windows sandbox ACL problems caused by mkdtemp's mode=0o700.
        root = Path(__file__).resolve().parents[1]
        directory = root / (".tmp_clarity_screening_" + uuid4().hex)
        directory.mkdir()
        try:
            yield str(directory)
        finally:
            self.assertEqual(directory.resolve().parent, root)
            shutil.rmtree(directory)

    def setUp(self):
        self.codebooks = {"screen": 'Instructions with literal JSON: {"ReviewFlag": 1}'}
        self.scenarios = [
            {
                "scenario_name": "luna_screen",
                "codebook_name": "screen",
                "provider": "openrouter",
                "model": "test-model",
                "temperature": 0.0,
                "n_runs": 1,
                "n_completions": 3,
            }
        ]
        self.data = prepare_clarity_data(
            pd.DataFrame(
                {
                    "id": ["a", "b"],
                    "question": ["Which one?", "What is the date?"],
                    "text": ["Source", "Source"],
                    "Rater_one_clarity": [0, 1],
                    "Rater_two_clarity": [0, 1],
                    "Rater_three_clarity": [0, 1],
                }
            )
        )

    def run_fake(self, directory, client, **kwargs):
        return run_screening_experiment(
            self.data,
            self.codebooks,
            self.scenarios,
            directory,
            client_factory=lambda scenario: client,
            cost_estimator=lambda usage, scenario: 0.02,
            **kwargs,
        )

    def test_preparation_keeps_unclear_rows_and_normalizes_headers(self):
        self.assertEqual(self.data.Id.tolist(), ["a", "b"])
        self.assertEqual(self.data.ReferenceClarity.tolist(), [0, 1])
        self.assertEqual(self.data.ReferenceUnclear.tolist(), [1, 0])
        self.assertEqual(
            self.data.HumanClarityLabels.tolist(), ["[0, 0, 0]", "[1, 1, 1]"]
        )

    def test_unlabelled_data_and_missing_text_are_not_stringified_nulls(self):
        data = prepare_clarity_data(
            pd.DataFrame({"Id": ["x"], "Question": [None], "Text": [np.nan]})
        )
        self.assertEqual(data.Question.iloc[0], "")
        self.assertEqual(data.Text.iloc[0], "")
        self.assertTrue(data.ReferenceClarity.isna().all())
        self.assertEqual(data.HumanClarityLabels.iloc[0], "[]")

    def test_missing_human_panel_does_not_fabricate_ground_truth(self):
        frame = pd.DataFrame(
            {
                "Id": ["x"],
                "Question": ["Q?"],
                "Text": ["T"],
                "Rater_a_clarity": [0],
                "Rater_b_clarity": [None],
                "Rater_c_clarity": [0],
            }
        )
        self.assertTrue(prepare_clarity_data(frame).ReferenceClarity.isna().all())

    def test_gt_only_reference_is_supported(self):
        frame = pd.DataFrame(
            {"Id": ["x"], "Question": ["Q?"], "Text": ["T"], "GT_clarity": [0]}
        )
        self.assertEqual(prepare_clarity_data(frame).ReferenceUnclear.iloc[0], 1)

    def test_invalid_references_and_duplicate_ids_raise(self):
        for labels in [[0, 2], [0, "unknown"]]:
            frame = pd.DataFrame(
                {
                    "Id": ["a", "b"],
                    "Question": ["Q", "Q"],
                    "Text": ["T", "T"],
                    "GT_clarity": labels,
                }
            )
            with self.assertRaisesRegex(ValueError, "Invalid clarity reference"):
                prepare_clarity_data(frame)
        duplicate = self.data.copy()
        duplicate.loc[1, "Id"] = "a"
        with self.assertRaisesRegex(ValueError, "unique"):
            prepare_clarity_data(duplicate)

    def test_no_human_labels_or_ids_in_prompt_and_braces_preserved(self):
        item = self.data.iloc[0].to_dict()
        item["Id"] = "PRIVATE_ID_NEVER_SEND"
        prompt = build_screening_prompt(self.codebooks["screen"], item)
        self.assertIn('{"ReviewFlag": 1}', prompt)
        self.assertIn('"child_question": "Which one?"', prompt)
        self.assertNotIn("PRIVATE_ID_NEVER_SEND", prompt)
        self.assertNotIn("Rater_", prompt)
        self.assertNotIn("ReferenceClarity", prompt)

    def test_strict_parser_accepts_fences_but_not_incidental_numbers(self):
        self.assertEqual(
            parse_screening_response("```json\n" + response(1) + "\n```")["flag"], 1
        )
        invalid = [
            "The question contains 1 error, so inspect it.",
            response(2),
            response(True),
            response("1"),
            '{"ReviewFlag": 0, "Reasoning": "Clear", "InterpretedQuestion": null}',
            '{"ReviewFlag": 1, "Reasoning": "", "InterpretedQuestion": null}',
            '{"ReviewFlag": 1, "Reasoning": "Doubt"}',
        ]
        for raw in invalid:
            with self.subTest(raw=raw), self.assertRaises((ValueError, TypeError)):
                parse_screening_response(raw)

    def test_three_policies_share_only_three_calls_per_item(self):
        with self.temporary_directory() as directory:
            client = FakeClient([response(x) for x in [0, 1, 0, 1, 0, 0]])
            raw, manifest = self.run_fake(Path(directory) / "run", client)
            policies = derive_screening_policies(self.data, raw, manifest)
            self.assertEqual(len(client.calls), 6)
            self.assertEqual(len(raw), 6)
            self.assertEqual(len(policies), 6)
            row = policies[policies.Id == "a"].set_index("policy")
            self.assertEqual(
                row.ReviewFlag.to_dict(),
                {"single": 0, "majority_of_3": 0, "any_of_3": 1},
            )
            self.assertAlmostEqual(raw.estimated_cost_usd.sum(), 0.12)

    def test_policy_rules_and_permissive_superset_for_all_votes(self):
        manifest = {"scenarios": self.scenarios}
        data = self.data.iloc[:1]
        for votes in product([0, 1], repeat=3):
            raw = pd.DataFrame(
                [
                    {
                        "scenario_name": "luna_screen",
                        "Id": "a",
                        "run": 1,
                        "completion": i,
                        "status": "ok",
                        "flag": flag,
                    }
                    for i, flag in enumerate(votes, 1)
                ]
            )
            policies = derive_screening_policies(data, raw, manifest).set_index(
                "policy"
            )
            self.assertEqual(policies.loc["single", "ReviewFlag"], votes[0])
            self.assertEqual(
                policies.loc["majority_of_3", "ReviewFlag"], int(sum(votes) >= 2)
            )
            self.assertEqual(policies.loc["any_of_3", "ReviewFlag"], max(votes))

    def test_api_and_parse_errors_are_checkpointed_and_force_review(self):
        with self.temporary_directory() as directory:
            client = FakeClient(
                [
                    response(0),
                    ConnectionError("offline"),
                    response(0),
                    response(0),
                    "bad JSON 0",
                    response(0),
                ]
            )
            raw, manifest = self.run_fake(Path(directory) / "run", client)
            self.assertEqual(
                raw.status.tolist(),
                ["ok", "api_error", "ok", "ok", "parse_error", "ok"],
            )
            self.assertEqual(raw.loc[4, "total_tokens"], 15)
            self.assertEqual(raw.loc[4, "estimated_cost_usd"], 0.02)
            policies = derive_screening_policies(self.data, raw, manifest)
            self.assertTrue(
                policies.loc[policies.policy != "single", "ReviewFlag"].eq(1).all()
            )
            self.assertTrue(
                policies.loc[policies.policy == "single", "ReviewFlag"].eq(0).all()
            )
            self.assertTrue(
                policies.loc[policies.policy != "single", "TechnicalReview"].all()
            )

    def test_resume_reuses_completed_attempts_including_errors(self):
        with self.temporary_directory() as directory:
            target = Path(directory) / "run"
            first = FakeClient(
                [response(0), ConnectionError("offline"), KeyboardInterrupt()]
            )
            with self.assertRaises(KeyboardInterrupt):
                self.run_fake(target, first)
            second = FakeClient([response(1)] * 4)
            raw, _ = self.run_fake(target, second, resume=True, max_new_calls=4)
            self.assertEqual(len(second.calls), 4)
            self.assertEqual(len(raw), 6)
            self.assertEqual(raw.status.tolist().count("api_error"), 1)
            no_more = FakeClient([])
            self.run_fake(target, no_more, resume=True, max_new_calls=0)
            self.assertEqual(no_more.calls, [])

    def test_resume_rejects_changed_prompt_before_calls(self):
        with self.temporary_directory() as directory:
            target = Path(directory) / "run"
            self.run_fake(target, FakeClient([response(0)] * 6))
            self.codebooks["screen"] += " changed"
            client = FakeClient([])
            with self.assertRaisesRegex(ValueError, "changed"):
                self.run_fake(target, client, resume=True)
            self.assertEqual(client.calls, [])

    def test_call_cap_checked_before_calls_and_no_overwrite(self):
        with self.temporary_directory() as directory:
            target = Path(directory) / "run"
            client = FakeClient([response(0)] * 6)
            with self.assertRaisesRegex(ValueError, "6 new calls"):
                self.run_fake(target, client, max_new_calls=5)
            self.assertFalse(target.exists())
            self.assertEqual(client.calls, [])
            self.run_fake(target, client)
            with self.assertRaisesRegex(ValueError, "already exists"):
                self.run_fake(target, client)

    def test_no_client_needed_to_load_saved_run(self):
        with self.temporary_directory() as directory:
            target = Path(directory) / "run"
            self.run_fake(target, FakeClient([response(0)] * 6))
            data, raw, manifest = load_screening_run(target)
            self.assertEqual(data.ReferenceUnclear.tolist(), [1, 0])
            self.assertEqual(len(raw), 6)
            self.assertEqual(manifest["schema_version"], 1)

    def test_repeated_errors_stop_early_with_checkpoint_intact(self):
        with self.temporary_directory() as directory:
            target = Path(directory) / "run"
            client = FakeClient([ConnectionError("offline")] * 6)
            with self.assertRaisesRegex(RuntimeError, "consecutive failures"):
                self.run_fake(target, client)
            _, raw, _ = load_screening_run(target)
            self.assertEqual(len(client.calls), 3)
            self.assertEqual(len(raw), 3)
            self.assertTrue(raw.status.eq("api_error").all())

    def test_positive_class_is_unclear_and_metrics_average_over_runs(self):
        rows = []
        for run, flags in [(1, [1, 1, 0, 0]), (2, [0, 1, 0, 0])]:
            for truth, flag in zip([1, 1, 0, 0], flags):
                rows.append(
                    {
                        "scenario_name": "s",
                        "policy": "single",
                        "run": run,
                        "ReferenceUnclear": truth,
                        "ReviewFlag": flag,
                        "TechnicalReview": False,
                    }
                )
        per_run, summary = compute_screening_metrics(pd.DataFrame(rows))
        self.assertEqual(per_run.unclear_recall.tolist(), [1, 0.5])
        self.assertEqual(summary.unclear_recall.iloc[0], 0.75)
        self.assertEqual(summary.missed_unclear.iloc[0], 0.5)
        self.assertEqual(summary.flagged_clear.iloc[0], 0)
        self.assertNotIn("unclear_recall_ci_low", summary)
        self.assertAlmostEqual(per_run.unclear_recall_ci_low.iloc[0], np.sqrt(0.025))

    def test_no_reference_leaves_metrics_undefined_but_reports_workload(self):
        policies = pd.DataFrame(
            {
                "scenario_name": ["s"],
                "policy": ["single"],
                "run": [1],
                "ReferenceUnclear": [None],
                "ReviewFlag": [1],
                "TechnicalReview": [True],
            }
        )
        per_run, summary = compute_screening_metrics(policies)
        self.assertEqual(per_run.n_labelled.iloc[0], 0)
        self.assertTrue(pd.isna(summary.unclear_recall.iloc[0]))
        self.assertEqual(summary.review_rate.iloc[0], 1)
        self.assertEqual(summary.technical_review_count.iloc[0], 1)

    def notebook_cells(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "exploratory_notebooks/chloe_clarity_screening.ipynb"
        return json.loads(path.read_text(encoding="utf-8"))["cells"]

    def test_notebook_default_execution_makes_no_paid_calls(self):
        import importlib

        self.addCleanup(
            importlib.reload,
            importlib.import_module("qualitative_analysis.clarity_screening"),
        )
        ns = {"__name__": "__main__"}

        def no_clients(scenario):
            self.fail("The default notebook must not construct an LLM client.")

        with patch(
            "IPython.display.display", lambda *args, **kwargs: None
        ), redirect_stdout(StringIO()):
            for cell in self.notebook_cells():
                if cell["cell_type"] == "code":
                    exec(
                        compile("".join(cell["source"]), "clarity-notebook", "exec"), ns
                    )
                    if "screening" in ns:
                        ns["screening"]._default_client = no_clients
        self.assertEqual(len(ns["data"]), 50)
        self.assertEqual(int(ns["data"].ReferenceUnclear.sum()), 4)
        self.assertEqual(len(ns["previously_missed"]), 2)
        self.assertTrue(ns["raw_completions"].empty)
        self.assertIsNone(ns["active_run_dir"])
        self.assertEqual(int(ns["workload"].planned_calls.sum()), 450)

    def test_notebook_mock_run_exports_paired_metrics_and_review_queue(self):
        # Synthetic votes exercise the notebook; these are not model results.
        import importlib

        self.addCleanup(
            importlib.reload,
            importlib.import_module("qualitative_analysis.clarity_screening"),
        )

        class PatternClient:
            def __init__(self, ns):
                self.ns, self.counts, self.calls = ns, {}, 0

            def get_response(self, **kwargs):
                self.calls += 1
                payload = json.loads(
                    kwargs["prompt"].rsplit("Données à examiner (JSON) :\n", 1)[1]
                )
                question = payload["child_question"]
                occurrence = self.counts.get(question, 0)
                self.counts[question] = occurrence + 1
                unclear = (
                    self.ns["data"]
                    .loc[self.ns["data"].ReferenceUnclear.eq(1), "Question"]
                    .tolist()
                )
                clear = (
                    self.ns["data"]
                    .loc[self.ns["data"].ReferenceUnclear.eq(0), "Question"]
                    .iloc[0]
                )
                votes = (
                    [0, 1, 1]
                    if question == unclear[0]
                    else (
                        [0, 1, 0]
                        if question in {unclear[1], clear}
                        else ([1, 1, 1] if question in unclear else [0, 0, 0])
                    )
                )
                return response(votes[occurrence % 3]), SimpleNamespace(
                    prompt_tokens=10, completion_tokens=5, total_tokens=15
                )

        with self.temporary_directory() as directory:
            ns = {"__name__": "__main__"}
            client = PatternClient(ns)
            with patch(
                "IPython.display.display", lambda *args, **kwargs: None
            ), redirect_stdout(StringIO()):
                for cell in self.notebook_cells():
                    if cell["cell_type"] != "code":
                        continue
                    text = "".join(cell["source"]).replace(
                        "RUN_LLM = False", "RUN_LLM = True"
                    )
                    exec(compile(text, "clarity-notebook-mocked", "exec"), ns)
                    if "screening" in ns:
                        ns["screening"]._default_client = lambda scenario: client
                        ns["screening"]._default_cost = lambda usage, scenario: 0.002
                    if "OUTPUT_DIR" in ns:
                        ns["OUTPUT_DIR"] = Path(directory) / "screening"
            self.assertEqual(client.calls, 450)
            self.assertEqual(len(ns["raw_completions"]), 450)
            self.assertEqual(len(ns["policy_results"]), 450)
            means = ns["metrics_summary"].set_index("policy")
            self.assertEqual(means.loc["single", "unclear_recall"], 0.5)
            self.assertEqual(means.loc["majority_of_3", "unclear_recall"], 0.75)
            self.assertEqual(means.loc["any_of_3", "unclear_recall"], 1)
            self.assertEqual(means.loc["any_of_3", "flagged_clear"], 1)
            self.assertEqual(len(ns["review_queue"]), 5)
            self.assertEqual(len(list(ns["active_run_dir"].glob("*.xlsx"))), 1)
            self.assertEqual(len(list(ns["active_run_dir"].glob("*.csv"))), 6)
            self.assertAlmostEqual(ns["raw_completions"].estimated_cost_usd.sum(), 0.9)
            self.assertTrue((ns["active_run_dir"] / "manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
