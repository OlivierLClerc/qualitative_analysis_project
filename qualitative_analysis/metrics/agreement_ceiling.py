"""Empirical agreement ceilings for one additional annotator.

The functions in this module find the best *single* label vector that could be
assigned to the observed items when it is compared with every human annotator.
They are descriptive, in-sample ceilings: they do not estimate performance on
new data and they must not be interpreted as confidence bounds.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def _complete_annotation_matrix(
    human_annotations: Any,
    labels: Sequence[Any],
) -> np.ndarray:
    """Return complete, label-valid rows as integer label indices."""
    if isinstance(human_annotations, pd.DataFrame):
        frame = human_annotations.copy()
    elif isinstance(human_annotations, dict):
        frame = pd.DataFrame(human_annotations)
    else:
        values = np.asarray(human_annotations, dtype=object)
        if values.ndim != 2:
            raise ValueError("human_annotations must be a two-dimensional matrix.")
        frame = pd.DataFrame(values)

    if frame.shape[1] < 1:
        raise ValueError("At least one human annotation column is required.")
    if len(labels) < 2:
        raise ValueError("At least two possible labels are required.")

    label_to_index = {label: index for index, label in enumerate(labels)}
    if len(label_to_index) != len(labels):
        raise ValueError("labels must not contain duplicates.")

    indexed = frame.apply(lambda column: column.map(label_to_index))
    indexed = indexed.dropna(axis=0, how="any")
    if indexed.empty:
        raise ValueError("No rows have a complete set of valid human annotations.")
    return indexed.to_numpy(dtype=int)


def _compositions(total: int, parts: int) -> Iterable[tuple[int, ...]]:
    """Yield non-negative integer vectors of length ``parts`` summing to total."""
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in _compositions(total - first, parts - 1):
            yield (first,) + rest


def _minimum_quota_assignment(
    item_label_costs: np.ndarray,
    label_counts: Sequence[int],
) -> tuple[float, np.ndarray]:
    """Minimize additive item costs while using each label a fixed number of times."""
    expanded_costs = np.repeat(
        item_label_costs,
        np.asarray(label_counts, dtype=int),
        axis=1,
    )
    row_indices, slot_indices = linear_sum_assignment(expanded_costs)
    slot_labels = np.repeat(
        np.arange(len(label_counts)),
        np.asarray(label_counts, dtype=int),
    )
    predictions = np.empty(item_label_costs.shape[0], dtype=int)
    predictions[row_indices] = slot_labels[slot_indices]
    return float(expanded_costs[row_indices, slot_indices].sum()), predictions


def _kappa_disagreement_weights(n_labels: int, weights: Optional[str]) -> np.ndarray:
    indices = np.arange(n_labels, dtype=float)
    distances = np.abs(indices[:, None] - indices[None, :])
    if weights is None:
        return (distances != 0).astype(float)
    if weights == "linear":
        return distances / (n_labels - 1)
    if weights == "quadratic":
        return (distances / (n_labels - 1)) ** 2
    raise ValueError("weights must be None, 'linear', or 'quadratic'.")


def compute_maximum_mean_kappa(
    human_annotations: Any,
    labels: Sequence[Any],
    weights: Optional[str] = None,
) -> dict[str, Any]:
    """Compute the exact in-sample maximum mean pairwise Cohen's kappa.

    A single synthetic annotation is optimized jointly against all human
    annotation columns. Rows with a missing or out-of-domain human annotation
    are excluded so every pairwise kappa uses the same items.
    """
    human = _complete_annotation_matrix(human_annotations, labels)
    n_items, n_humans = human.shape
    n_labels = len(labels)
    disagreement = _kappa_disagreement_weights(n_labels, weights)
    human_marginals = (
        np.stack(
            [
                np.bincount(human[:, rater], minlength=n_labels)
                for rater in range(n_humans)
            ]
        )
        / n_items
    )

    best_score = -np.inf
    best_prediction: Optional[np.ndarray] = None

    for label_counts in _compositions(n_items, n_labels):
        model_marginal = np.asarray(label_counts, dtype=float) / n_items
        expected_disagreement = np.asarray(
            [
                np.sum(disagreement * np.outer(model_marginal, human_marginals[rater]))
                for rater in range(n_humans)
            ]
        )
        # Cohen's kappa is undefined for any constant/degenerate pair.
        if np.any(expected_disagreement <= np.finfo(float).eps):
            continue

        item_label_costs = np.zeros((n_items, n_labels), dtype=float)
        for candidate_label in range(n_labels):
            pair_costs = disagreement[candidate_label, human]
            item_label_costs[:, candidate_label] = np.mean(
                pair_costs / expected_disagreement[None, :], axis=1
            )

        observed_ratio, prediction = _minimum_quota_assignment(
            item_label_costs,
            label_counts,
        )
        score = 1.0 - observed_ratio / n_items
        if score > best_score:
            best_score = score
            best_prediction = prediction

    if best_prediction is None:
        best_score = float("nan")
        prediction_labels: list[Any] = []
    else:
        prediction_labels = [labels[index] for index in best_prediction]

    return {
        "maximum_mean_kappa": float(best_score),
        "n_items": int(n_items),
        "n_human_annotators": int(n_humans),
        "optimized_predictions": prediction_labels,
        "interpretation": "exact_in_sample_ceiling",
    }


def _krippendorff_distance_matrix(
    labels: Sequence[Any],
    level_of_measurement: str,
    value_frequencies: np.ndarray,
) -> np.ndarray:
    n_labels = len(labels)
    if level_of_measurement == "nominal":
        return (np.arange(n_labels)[:, None] != np.arange(n_labels)[None, :]).astype(
            float
        )

    if level_of_measurement == "ordinal":
        distances = np.zeros((n_labels, n_labels), dtype=float)
        for first in range(n_labels):
            for second in range(n_labels):
                low, high = sorted((first, second))
                between = value_frequencies[low : high + 1].sum()
                endpoint_half = (value_frequencies[low] + value_frequencies[high]) / 2
                distances[first, second] = (between - endpoint_half) ** 2
        return distances

    numeric_labels = np.asarray(labels, dtype=float)
    differences = numeric_labels[:, None] - numeric_labels[None, :]
    if level_of_measurement == "interval":
        return differences**2
    if level_of_measurement == "ratio":
        sums = numeric_labels[:, None] + numeric_labels[None, :]
        return (
            np.divide(
                differences,
                sums,
                out=np.zeros_like(differences),
                where=sums != 0,
            )
            ** 2
        )
    raise ValueError(
        "level_of_measurement must be 'nominal', 'ordinal', 'interval', or 'ratio'."
    )


def compute_maximum_replacement_alpha(
    human_annotations: Any,
    labels: Sequence[Any],
    level_of_measurement: str = "ordinal",
) -> dict[str, Any]:
    """Compute the exact in-sample maximum mean model-replacement alpha.

    The optimized synthetic annotator replaces each human in turn. The returned
    ceiling is the maximum possible mean Krippendorff alpha across those
    replacement panels, matching the project's non-inferiority comparison.
    """
    human = _complete_annotation_matrix(human_annotations, labels)
    n_items, n_humans = human.shape
    if n_humans < 2:
        raise ValueError("At least two human annotators are required.")
    n_labels = len(labels)
    replacement_groups = list(combinations(range(n_humans), n_humans - 1))

    fixed_item_counts = []
    fixed_total_counts = []
    for group in replacement_groups:
        counts = np.zeros((n_items, n_labels), dtype=float)
        for rater in group:
            counts[np.arange(n_items), human[:, rater]] += 1
        fixed_item_counts.append(counts)
        fixed_total_counts.append(counts.sum(axis=0))

    best_score = -np.inf
    best_prediction: Optional[np.ndarray] = None

    for label_counts in _compositions(n_items, n_labels):
        candidate_counts = np.asarray(label_counts, dtype=float)
        group_distances = []
        expected_denominators = []
        valid = True

        for fixed_counts in fixed_total_counts:
            value_frequencies = fixed_counts + candidate_counts
            distances = _krippendorff_distance_matrix(
                labels,
                level_of_measurement,
                value_frequencies,
            )
            expected = (
                np.outer(value_frequencies, value_frequencies)
                - np.diag(value_frequencies)
            ) / (value_frequencies.sum() - 1)
            denominator = float(np.sum(expected * distances))
            if denominator <= np.finfo(float).eps:
                valid = False
                break
            group_distances.append(distances)
            expected_denominators.append(denominator)
        if not valid:
            continue

        item_label_costs = np.zeros((n_items, n_labels), dtype=float)
        for candidate_label in range(n_labels):
            for fixed_items, distances, denominator in zip(
                fixed_item_counts,
                group_distances,
                expected_denominators,
            ):
                augmented = fixed_items.copy()
                augmented[:, candidate_label] += 1
                unnormalized = (
                    augmented[:, :, None] * augmented[:, None, :]
                    - augmented[:, :, None] * np.eye(n_labels, dtype=float)[None, :, :]
                )
                coincidences = unnormalized / (n_humans - 1)
                item_label_costs[:, candidate_label] += (
                    coincidences * distances[None, :, :]
                ).sum(axis=(1, 2)) / denominator
            item_label_costs[:, candidate_label] /= len(replacement_groups)

        observed_ratio, prediction = _minimum_quota_assignment(
            item_label_costs,
            label_counts,
        )
        score = 1.0 - observed_ratio
        if score > best_score:
            best_score = score
            best_prediction = prediction

    if best_prediction is None:
        best_score = float("nan")
        prediction_labels: list[Any] = []
    else:
        prediction_labels = [labels[index] for index in best_prediction]

    return {
        "maximum_mean_replacement_alpha": float(best_score),
        "n_items": int(n_items),
        "n_human_annotators": int(n_humans),
        "optimized_predictions": prediction_labels,
        "interpretation": "exact_in_sample_ceiling",
    }
