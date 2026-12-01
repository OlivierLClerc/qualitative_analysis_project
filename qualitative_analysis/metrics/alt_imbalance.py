"""Opt-in IPW sensitivity analysis for discrete ALT (paper Appendix D.1).

This does not change the ordinary ALT implementation or notebook defaults.
Source: https://arxiv.org/html/2501.10970v4#A4.SS1
"""

from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import t

from .alt_test import benjamini_yekutieli_correction, convert_labels


def run_alt_test_ipw(
    df: pd.DataFrame,
    annotation_columns: List[str],
    model_col: str = "ModelPrediction",
    epsilon: float = 0.2,
    alpha: float = 0.05,
    labels: Optional[List[Any]] = None,
    label_type: str = "auto",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Balance observed reference classes using inverse-probability weights.

    For each excluded human j, form a majority from *the other humans only*,
    randomly breaking tied modes using a seeded generator. Let w_i = n/n_class
    for that leave-one-out reference. Weight the usual ALT win differences
    d_i = W_h - W_f, using the weighted mean, weighted population variance,
    and Kish effective sample size from Appendix D.1. Ties in alignment still
    count as a win for both parties, as in ordinary ALT.

    The appendix gives a t statistic but not its degrees of freedom; here the
    one-sided approximation uses df = effective_n - 1. The variance is centered
    on the weighted mean (the appendix's notation for that center is ambiguous).
    These choices are returned explicitly, and low effective sample sizes are
    flagged. Results are exploratory, especially with very few minority items.

    Only complete human panels with nonmissing predictions are used. Absent
    reference classes cannot be recovered by weighting: coverage is reported,
    not silently treated as evidence of performance on those classes.
    """
    if len(annotation_columns) < 3 or len(set(annotation_columns)) != len(
        annotation_columns
    ):
        raise ValueError("IPW ALT requires at least three distinct human columns.")
    if model_col in annotation_columns:
        raise ValueError("The model column cannot also be a human column.")
    if not np.isfinite(epsilon) or not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be finite and between 0 and 1.")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between 0 and 1.")
    required = annotation_columns + [model_col]
    missing_columns = [column for column in required if column not in df]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns!r}")
    valid = df[required].notna() & df[required].ne("")
    reference_complete = valid[annotation_columns].all(axis=1)
    selected = df.loc[valid.all(axis=1), required]
    if len(selected) < 2:
        raise ValueError("IPW ALT requires at least two complete, predicted items.")

    converted = {
        column: convert_labels(selected[column].tolist(), label_type)
        for column in required
    }
    configured_labels = (
        convert_labels(list(labels), label_type) if labels is not None else None
    )
    if configured_labels is not None:
        if not configured_labels or len(set(configured_labels)) != len(
            configured_labels
        ):
            raise ValueError("labels must contain distinct allowed classes.")
        for column, values in converted.items():
            if any(value not in configured_labels for value in values):
                raise ValueError(f"Column {column!r} contains an unconfigured label.")

    humans = np.array([converted[c] for c in annotation_columns], dtype=object).T
    model = np.array(converted[model_col], dtype=object)
    n, m = humans.shape
    if configured_labels is None:
        configured_labels = sorted(
            set(humans.ravel()), key=lambda x: (type(x).__name__, repr(x))
        )
    generators = [
        np.random.default_rng(seed)
        for seed in np.random.SeedSequence(random_state).spawn(m)
    ]
    comparisons = []
    for j, column in enumerate(annotation_columns):
        others = np.delete(humans, j, axis=1)
        llm_scores = np.mean(others == model[:, None], axis=1)
        human_scores = np.mean(others == humans[:, j, None], axis=1)
        wins_f = (llm_scores >= human_scores).astype(float)
        wins_h = (human_scores >= llm_scores).astype(float)
        differences = wins_h - wins_f

        gold = []
        n_tied = 0
        for row in others:
            counts = Counter(row)
            top_count = max(counts.values())
            modes = sorted(
                (label for label, count in counts.items() if count == top_count),
                key=lambda x: (type(x).__name__, repr(x)),
            )
            if len(modes) > 1:
                n_tied += 1
                gold.append(modes[int(generators[j].integers(len(modes)))])
            else:
                gold.append(modes[0])
        class_counts = Counter(gold)
        weights = np.array([n / class_counts[label] for label in gold])
        weight_sum = float(weights.sum())
        mean = float(np.average(differences, weights=weights))
        variance = float(np.average((differences - mean) ** 2, weights=weights))
        effective_n = float(weight_sum**2 / np.sum(weights**2))
        degrees_of_freedom = effective_n - 1
        standard_error = float(np.sqrt(variance / effective_n))
        if degrees_of_freedom <= 0:
            statistic, pvalue = np.nan, np.nan
        elif standard_error == 0:
            # No observed variability: reject only when strictly below epsilon.
            statistic = (
                -np.inf if mean < epsilon else (np.inf if mean > epsilon else 0.0)
            )
            pvalue = 0.0 if mean < epsilon else 1.0
        else:
            statistic = float((mean - epsilon) / standard_error)
            pvalue = float(t.cdf(statistic, df=degrees_of_freedom))
        comparisons.append(
            {
                "excluded_annotator": column,
                "n_items": n,
                "n_tied_references": n_tied,
                "reference_labels": gold,
                "class_counts": dict(class_counts),
                "missing_reference_classes": [
                    label for label in configured_labels if label not in class_counts
                ],
                "effective_n": effective_n,
                "low_effective_n": effective_n < 30,
                "rho_f": float(np.average(wins_f, weights=weights)),
                "rho_h": float(np.average(wins_h, weights=weights)),
                "mean_difference": mean,
                "weighted_variance": variance,
                "standard_error": standard_error,
                "t_statistic": statistic,
                "degrees_of_freedom": degrees_of_freedom,
                "p_value": pvalue,
            }
        )
    pvalues = [row["p_value"] for row in comparisons]
    rejections = benjamini_yekutieli_correction(pvalues, alpha=alpha)
    for row, rejection in zip(comparisons, rejections):
        row["reject_null"] = rejection
    winning_rate = float(np.mean(rejections))
    return {
        "method": "Appendix D.1 IPW; weighted population variance; t df = effective_n - 1",
        "epsilon": epsilon,
        "alpha": alpha,
        "random_state": random_state,
        "n_items": n,
        "n_complete_reference_items": int(reference_complete.sum()),
        "n_missing_model_predictions": int(
            (reference_complete & ~valid[model_col]).sum()
        ),
        "annotator_columns": list(annotation_columns),
        "pvals": pvalues,
        "rejections": rejections,
        "winning_rate": winning_rate,
        "average_advantage_probability": float(
            np.mean([row["rho_f"] for row in comparisons])
        ),
        "passed_alt_test": winning_rate >= 0.5,
        "class_coverage_complete": all(
            not row["missing_reference_classes"] for row in comparisons
        ),
        "comparisons": comparisons,
    }
