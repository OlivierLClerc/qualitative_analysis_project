import itertools
import unittest

import krippendorff
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from qualitative_analysis.metrics.agreement_ceiling import (
    compute_maximum_mean_kappa,
    compute_maximum_replacement_alpha,
)
from qualitative_analysis.metrics.kappa import compute_kappa_metrics
from qualitative_analysis.metrics.krippendorff import (
    compute_krippendorff_non_inferiority,
    krippendorff_results_to_dataframe,
)


class AgreementCeilingTests(unittest.TestCase):
    def test_maximum_mean_kappa_matches_brute_force(self) -> None:
        humans = np.asarray([[0, 1, 2], [1, 1, 2], [2, 2, 1], [1, 0, 1]], dtype=int)
        labels = [0, 1, 2]
        result = compute_maximum_mean_kappa(humans, labels, weights="linear")

        brute_force_scores = []
        for prediction in itertools.product(labels, repeat=len(humans)):
            kappas = [
                cohen_kappa_score(
                    prediction,
                    humans[:, rater],
                    labels=labels,
                    weights="linear",
                )
                for rater in range(humans.shape[1])
            ]
            if np.isfinite(kappas).all():
                brute_force_scores.append(np.mean(kappas))

        self.assertAlmostEqual(result["maximum_mean_kappa"], max(brute_force_scores))
        self.assertEqual(result["n_items"], len(humans))

    def test_maximum_replacement_alpha_matches_brute_force(self) -> None:
        humans = np.asarray([[0, 1, 2], [1, 1, 2], [2, 2, 1], [1, 0, 1]], dtype=int)
        labels = [0, 1, 2]
        result = compute_maximum_replacement_alpha(
            humans,
            labels,
            level_of_measurement="ordinal",
        )

        brute_force_scores = []
        for prediction in itertools.product(labels, repeat=len(humans)):
            replacement_alphas = []
            for omitted in range(humans.shape[1]):
                panel = [
                    humans[:, rater]
                    for rater in range(humans.shape[1])
                    if rater != omitted
                ] + [np.asarray(prediction)]
                replacement_alphas.append(
                    krippendorff.alpha(
                        np.vstack(panel),
                        value_domain=labels,
                        level_of_measurement="ordinal",
                    )
                )
            brute_force_scores.append(np.mean(replacement_alphas))

        self.assertAlmostEqual(
            result["maximum_mean_replacement_alpha"], max(brute_force_scores)
        )

    def test_kappa_output_places_ceiling_after_observed_metric(self) -> None:
        rows = []
        humans = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0]]
        for model, ratings in zip([0, 1, 1, 0], humans):
            rows.append(
                {
                    "prompt_name": "prompt",
                    "iteration": 1,
                    "run": 1,
                    "split": "train",
                    "ModelPrediction": model,
                    "human_a": ratings[0],
                    "human_b": ratings[1],
                    "human_c": ratings[2],
                }
            )

        table, _ = compute_kappa_metrics(
            pd.DataFrame(rows),
            annotation_columns=["human_a", "human_b", "human_c"],
            labels=[0, 1],
            show_runs=False,
        )
        columns = table.columns.tolist()
        observed_index = columns.index("mean_kappa_llm_human")
        self.assertEqual(columns[observed_index + 1], "maximum_mean_kappa_llm_human")

    def test_krippendorff_output_contains_adjacent_ceiling_column(self) -> None:
        humans = [[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 0, 0]]
        rows = []
        for model, ratings in zip([0, 1, 1, 0], humans):
            rows.append(
                {
                    "prompt_name": "prompt",
                    "iteration": 1,
                    "run": 1,
                    "split": "train",
                    "ModelPrediction": model,
                    "human_a": ratings[0],
                    "human_b": ratings[1],
                    "human_c": ratings[2],
                }
            )
        results = compute_krippendorff_non_inferiority(
            pd.DataFrame(rows),
            annotation_columns=["human_a", "human_b", "human_c"],
            n_bootstrap=5,
            verbose=False,
            labels=[0, 1],
        )
        table = krippendorff_results_to_dataframe(results)
        columns = table.columns.tolist()
        observed_index = columns.index("alpha_model")
        self.assertEqual(columns[observed_index + 1], "maximum_possible_alpha_model")
        self.assertGreaterEqual(
            table.iloc[0]["maximum_possible_alpha_model"],
            table.iloc[0]["alpha_model"],
        )


if __name__ == "__main__":
    unittest.main()
