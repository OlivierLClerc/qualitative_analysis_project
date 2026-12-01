"""
scenario_runner.py

This module provides functions for running multiple scenarios with language models,
computing metrics, and aggregating results across multiple runs. It's designed to
support both notebook and application workflows for qualitative analysis tasks.

Dependencies:
    - pandas
    - numpy
    - sklearn.model_selection (train_test_split)
    - qualitative_analysis.prompt_engineering (run_iterative_prompt_improvement)
    - qualitative_analysis.alt_test (benjamini_yekutieli_correction)
    - qualitative_analysis.evaluation (compute_classification_metrics, compute_all_kappas)

Functions:
    - process_scenario(scenario, labeled_data, annotation_columns, labels, epsilon, verbose):
        Processes a single scenario with the specified parameters.
        
    - run_scenarios(scenarios, labeled_data, annotation_columns, labels, n_runs, verbose):
        Runs multiple scenarios and returns aggregated results.
"""

import json

import pandas as pd
from sklearn.model_selection import train_test_split
from typing import List, Dict, Any, Optional, Tuple
from qualitative_analysis.prompt_engineering import run_iterative_prompt_improvement
from qualitative_analysis.model_interaction import get_llm_client
from qualitative_analysis.notebooks_functions import process_general_verbatims
from qualitative_analysis.parsing import parse_llm_response
from qualitative_analysis.cost_estimation import openai_api_calculate_cost
import qualitative_analysis.config as config


def _coerce_to_valid_label(value: Any, labels: List[Any]) -> Any:
    """Return the canonical configured label matching ``value``.

    JSON responses commonly encode numeric labels as strings.  Matching against
    the configured labels here both normalizes those values and prevents an
    out-of-range model response from silently reaching the metrics pipeline.
    """
    if not labels:
        raise ValueError("At least one valid label must be configured.")
    if pd.isna(value):
        raise ValueError("The model prediction is missing.")

    value_text = str(value).strip()
    for label in labels:
        if value == label or value_text == str(label).strip():
            return label

        # Accept equivalent numeric spellings such as "1.0" for label 1.
        try:
            if float(value) == float(label):
                return label
        except (TypeError, ValueError):
            pass

    raise ValueError(
        f"Model prediction {value!r} is outside the configured labels {labels!r}."
    )


def _attach_prediction(
    raw_row: Dict[str, Any],
    prediction_df: pd.DataFrame,
    verbatim: str,
    selected_fields: Any,
    labels: List[Any],
    sample_id: Any,
    split: str,
    prediction_position: Any = None,
) -> None:
    """Attach one validated prediction and its auxiliary fields to a result row."""
    if prediction_position is not None:
        if prediction_position >= len(prediction_df):
            raise ValueError(
                f"No model prediction found for {split} sample {sample_id!r}."
            )
        prediction = prediction_df.iloc[prediction_position]
        if prediction.get("Verbatim") != verbatim:
            raise ValueError(
                f"Prediction order mismatch for {split} sample {sample_id!r}."
            )
    else:
        matching_pred = prediction_df[prediction_df["Verbatim"] == verbatim]
        if matching_pred.empty:
            raise ValueError(
                f"No model prediction found for {split} sample {sample_id!r}."
            )
        prediction = matching_pred.iloc[0]

    # ``Label`` is the post-processed value returned by
    # process_general_verbatims (including majority voting).  Parsed fields may
    # come from an individual completion, so they must not take precedence.
    if "Label" in prediction_df.columns:
        candidate = prediction["Label"]
    elif selected_fields and selected_fields[0] in prediction_df.columns:
        candidate = prediction[selected_fields[0]]
    else:
        raise ValueError(
            f"Prediction for {split} sample {sample_id!r} has no label field."
        )

    for column in prediction_df.columns:
        if column in {"Verbatim", "Label"}:
            continue
        raw_row[column] = prediction[column]

    if pd.isna(candidate):
        # A request/parsing failure is already represented by an error row.
        # Retain it for export and coverage reporting instead of aborting a
        # scenario after its remaining API calls have completed.
        raw_row["ModelPrediction"] = None
        if not isinstance(raw_row.get("Error"), str) or not raw_row["Error"]:
            raw_row["Error"] = (
                f"The model prediction is missing for {split} sample {sample_id!r}."
            )
        for field in selected_fields or []:
            raw_row[field] = None
        return

    raw_row["ModelPrediction"] = _coerce_to_valid_label(candidate, labels)


def _compose_evaluated_prompt(scenario: Dict[str, Any]) -> str:
    """Return the exact prompt sent to LLM1 for a non-refined scenario."""
    prompt_template = scenario["template"]
    response_template = scenario.get("response_template")
    if scenario.get("json_output", False) and response_template:
        return f"{prompt_template}\n\n{response_template}"
    return prompt_template


def select_best_scenario_for_full_dataset(
    scenarios: List[Dict[str, Any]],
    detailed_results_df: pd.DataFrame,
    kappa_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build the deployable scenario selected by aggregate validation kappa.

    Refined prompt templates are stored sparsely in ``detailed_results_df``—
    once per evaluated scenario iteration—to avoid repeating a potentially
    large prompt on every sample row.  This function retrieves the exact
    template associated with the winning metric row and disables refinement
    for the subsequent full-dataset classification.
    """
    required_kappa_columns = {"prompt_name", "iteration", "run"}
    missing_kappa_columns = required_kappa_columns.difference(kappa_df.columns)
    if missing_kappa_columns:
        raise ValueError(
            "Kappa results are missing required columns: "
            f"{sorted(missing_kappa_columns)!r}."
        )

    aggregated_kappa = kappa_df.loc[kappa_df["run"] == "aggregated"].copy()
    score_column = (
        "kappa_GT_val"
        if (
            "kappa_GT_val" in aggregated_kappa
            and aggregated_kappa["kappa_GT_val"].notna().any()
        )
        else "kappa_GT_train"
    )
    if score_column not in aggregated_kappa:
        raise ValueError(f"Kappa results do not contain {score_column!r}.")
    if aggregated_kappa.empty or aggregated_kappa[score_column].isna().all():
        raise ValueError("No aggregate kappa result is available to select a prompt.")

    best_metric_row = aggregated_kappa.loc[aggregated_kappa[score_column].idxmax()]
    best_prompt_name = best_metric_row["prompt_name"]
    best_iteration = int(best_metric_row["iteration"])

    matching_scenarios = [
        scenario.copy()
        for scenario in scenarios
        if scenario["prompt_name"] == best_prompt_name
    ]
    if not matching_scenarios:
        raise ValueError(
            f"The best evaluated prompt {best_prompt_name!r} is not defined in "
            "the current scenarios."
        )
    if len(matching_scenarios) > 1:
        raise ValueError(f"Scenario name {best_prompt_name!r} is not unique.")

    best_scenario = matching_scenarios[0]
    stored_prompt_template = None
    if "prompt_template" in detailed_results_df.columns:
        scenario_rows = detailed_results_df.loc[
            detailed_results_df["prompt_name"] == best_prompt_name
        ].copy()
        result_iterations = pd.to_numeric(
            scenario_rows.get("iteration"), errors="coerce"
        )
        if "prompt_iteration" in scenario_rows.columns:
            prompt_iterations = pd.to_numeric(
                scenario_rows["prompt_iteration"], errors="coerce"
            )
            result_iterations = prompt_iterations.combine_first(result_iterations)

        prompt_values = scenario_rows.loc[
            result_iterations == best_iteration, "prompt_template"
        ].dropna()
        unique_prompts = [
            prompt
            for prompt in dict.fromkeys(prompt_values.tolist())
            if isinstance(prompt, str) and prompt.strip()
        ]
        if len(unique_prompts) > 1:
            raise ValueError(
                f"Multiple prompt templates were stored for {best_prompt_name!r}, "
                f"iteration {best_iteration}."
            )
        if unique_prompts:
            stored_prompt_template = unique_prompts[0]

    original_iteration = int(best_scenario.get("iteration", 1))
    if stored_prompt_template is not None:
        best_scenario["template"] = stored_prompt_template
    elif best_iteration != original_iteration:
        raise ValueError(
            f"The selected refined prompt {best_prompt_name!r}, iteration "
            f"{best_iteration}, is missing from the detailed results. Rerun prompt "
            "refinement with the current pipeline before classifying the full dataset."
        )

    best_scenario["prompt_name"] = (
        f"{best_prompt_name}_iteration_{best_iteration}_full_dataset"
    )
    best_scenario["subsample_size"] = -1
    best_scenario["use_validation_set"] = False
    # The selected prompt is already frozen. Running refinement again on the
    # full dataset would both waste calls and require human labels.
    best_scenario["max_iterations"] = 1

    selection = {
        "prompt_name": best_prompt_name,
        "iteration": best_iteration,
        "score_column": score_column,
        "score": best_metric_row[score_column],
        "used_stored_prompt": stored_prompt_template is not None,
    }
    return best_scenario, selection


def process_scenario(
    scenario: Dict[str, Any],
    labeled_data: pd.DataFrame,
    annotation_columns: List[str],
    labels: List[Any],
    epsilon: float = 0.2,
    verbose: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Process a single scenario with the specified parameters.

    Parameters
    ----------
    scenario : Dict[str, Any]
        Dictionary containing scenario configuration parameters.
    labeled_data : pd.DataFrame
        DataFrame containing labeled data.
    annotation_columns : List[str]
        List of column names containing human annotations.
    labels : List[Any]
        List of valid labels.
    verbose : bool, optional
        Whether to print verbose output, by default True

    Returns
    -------
    Tuple[List[Dict[str, Any]], Dict[str, Any]]
        A tuple containing:
        - A list of dictionaries with results from each run
        - A dictionary with the best prompt and accuracy
    """
    # Extract data configuration from scenario
    subsample_size = scenario.get("subsample_size", 20)
    use_validation_set = scenario.get("use_validation_set", True)
    validation_size = scenario.get("validation_size", 10)
    random_state = scenario.get("random_state", 42)

    # Step 1: Get a stratified subset of samples or use full dataset
    if subsample_size == "all" or subsample_size == -1 or subsample_size == "annotated":
        # Use all labeled data
        data_subset = labeled_data
        print(f"Using all labeled data: {len(data_subset)} samples")
    else:
        # Use a subset as before
        data_subset, _ = train_test_split(
            labeled_data,
            train_size=subsample_size,
            # stratify=labeled_data['label'] if 'label' in labeled_data.columns else None,
            random_state=random_state,
        )

    # Step 2: Split subset into train/val if use_validation_set is True
    if use_validation_set:
        train_data, val_data = train_test_split(
            data_subset,
            test_size=validation_size,
            # stratify=data_subset['label'] if 'label' in data_subset.columns else None,
            random_state=random_state,
        )
        print(
            f"Scenario '{scenario['prompt_name']}' - Train size: {len(train_data)}, Val size: {len(val_data)}"
        )
    else:
        # Use all data for training
        train_data = data_subset
        val_data = None  # No validation set
        print(
            f"Scenario '{scenario['prompt_name']}' - Train size (all data): {len(train_data)}, No validation set"
        )

    # Run the iterative prompt improvement
    best_prompt, best_accuracy, iteration_rows = run_iterative_prompt_improvement(
        scenario=scenario,
        train_data=train_data,
        val_data=val_data,  # This can now be None
        annotation_columns=annotation_columns,
        labels=labels,
        # A consensus GT column supports refinement, but not a human-panel ALT.
        alt_test=len(annotation_columns) >= 3,
        errors_examples=0.5,
        examples_to_give=4,
        epsilon=epsilon,
        verbose=verbose,
    )

    best_iteration = next(
        (
            row["iteration"]
            for row in iteration_rows
            if row.get("is_best_iteration", False)
        ),
        None,
    )

    # Return the results
    return iteration_rows, {
        "best_prompt": best_prompt,
        "best_accuracy": best_accuracy,
        "best_iteration": best_iteration,
    }


def process_scenario_raw(
    scenario: Dict[str, Any],
    data: pd.DataFrame,
    annotation_columns: List[str],
    labels: List[Any],
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Process a single scenario and return only the raw data with model predictions and metadata.

    Parameters
    ----------
    scenario : Dict[str, Any]
        Dictionary containing scenario configuration parameters.
    data : pd.DataFrame
        DataFrame containing labeled data.
    annotation_columns : List[str]
        List of column names containing human annotations.
    labels : List[Any]
        List of valid labels.
    verbose : bool, optional
        Whether to print verbose output, by default True

    Returns
    -------
    List[Dict[str, Any]]
        A list of dictionaries with raw data for each sample
    """
    # Extract data configuration from scenario
    subsample_size = scenario.get("subsample_size", 20)
    use_validation_set = scenario.get("use_validation_set", True)
    validation_size = scenario.get("validation_size", 10)
    random_state = scenario.get("random_state", 42)

    # Step 1: Get a stratified subset of samples or use full dataset
    if subsample_size == "all" or subsample_size == -1 or subsample_size == "annotated":
        # Use all labeled data
        data_subset = data
        print(f"Using all labeled data: {len(data_subset)} samples")
    else:
        # Use a subset as before
        data_subset, _ = train_test_split(
            data,
            train_size=subsample_size,
            # stratify=labeled_data['label'] if 'label' in labeled_data.columns else None,
            random_state=random_state,
        )

    # Step 2: Split subset into train/val if use_validation_set is True
    if use_validation_set:
        train_data, val_data = train_test_split(
            data_subset,
            test_size=validation_size,
            # stratify=data_subset['label'] if 'label' in data_subset.columns else None,
            random_state=random_state,
        )
        print(
            f"Scenario '{scenario['prompt_name']}' - Train size: {len(train_data)}, Val size: {len(val_data)}"
        )
    else:
        # Use all data for training
        train_data = data_subset
        val_data = None  # No validation set
        print(
            f"Scenario '{scenario['prompt_name']}' - Train size (all data): {len(train_data)}, No validation set"
        )

    # Get iteration from scenario or default to 1
    iteration = scenario.get("iteration", 1)

    # Get the prompt template from the scenario
    prompt_template = scenario["template"]

    # Get other parameters from the scenario
    provider_1 = scenario["provider_llm1"]
    model_name_1 = scenario["model_name_llm1"]
    temperature_llm1 = scenario["temperature_llm1"]
    prefix_llm1 = scenario.get("prefix", None)
    response_template = scenario.get("response_template", None)
    json_output = scenario.get("json_output", False)
    selected_fields = scenario.get("selected_fields", None)
    n_completions = scenario.get("n_completions", 1)
    majority_vote_fields = scenario.get("majority_vote_fields")
    field_valid_labels = scenario.get("field_valid_labels")
    reasoning_fields_by_vote_field = scenario.get("reasoning_fields_by_vote_field")
    null_fields_when_primary = scenario.get("null_fields_when_primary")

    # Initialize LLM client

    llm1_client = get_llm_client(
        provider=provider_1, config=config.MODEL_CONFIG[provider_1], model=model_name_1
    )

    # Prepare the full prompt
    if json_output and response_template:
        full_prompt = f"{prompt_template}\n\n{response_template}"
    else:
        full_prompt = prompt_template

    # Create raw data rows
    raw_data_rows = []

    # Process train data
    train_pred_df, train_cost_info, train_totals = process_general_verbatims(
        verbatims_subset=train_data["verbatim"].tolist(),
        llm_client=llm1_client,
        model_name=model_name_1,
        prompt_template=full_prompt,
        label_field=prefix_llm1,
        temperature=temperature_llm1,
        verbose=verbose,
        json_output=json_output,
        selected_fields=selected_fields,
        valid_labels=labels,
        n_completions=n_completions,
        majority_vote_fields=majority_vote_fields,
        field_valid_labels=field_valid_labels,
        reasoning_fields_by_vote_field=reasoning_fields_by_vote_field,
        null_fields_when_primary=null_fields_when_primary,
        provider=provider_1,
    )

    # Add train data with real model predictions
    for prediction_position, (i, row) in enumerate(train_data.iterrows()):
        raw_row = {
            "sample_id": i,
            "split": "train",
            "verbatim": row["verbatim"],
            "iteration": iteration,  # Add iteration column
        }

        # Add human annotations
        for col in annotation_columns:
            if col in row:
                raw_row[col] = row[col]

        _attach_prediction(
            raw_row,
            train_pred_df,
            row["verbatim"],
            selected_fields,
            labels,
            i,
            "train",
            prediction_position,
        )

        raw_data_rows.append(raw_row)

    # Process validation data if available
    if val_data is not None:
        val_pred_df, val_cost_info, val_totals = process_general_verbatims(
            verbatims_subset=val_data["verbatim"].tolist(),
            llm_client=llm1_client,
            model_name=model_name_1,
            prompt_template=full_prompt,
            label_field=prefix_llm1,
            temperature=temperature_llm1,
            verbose=verbose,
            json_output=json_output,
            selected_fields=selected_fields,
            valid_labels=labels,
            n_completions=n_completions,
            majority_vote_fields=majority_vote_fields,
            field_valid_labels=field_valid_labels,
            reasoning_fields_by_vote_field=reasoning_fields_by_vote_field,
            null_fields_when_primary=null_fields_when_primary,
            provider=provider_1,
        )

        # Add validation data with real model predictions
        for prediction_position, (i, row) in enumerate(val_data.iterrows()):
            raw_row = {
                "sample_id": i,
                "split": "val",
                "verbatim": row["verbatim"],
                "iteration": iteration,  # Add iteration column
            }

            # Add human annotations
            for col in annotation_columns:
                if col in row:
                    raw_row[col] = row[col]

            _attach_prediction(
                raw_row,
                val_pred_df,
                row["verbatim"],
                selected_fields,
                labels,
                i,
                "validation",
                prediction_position,
            )

            raw_data_rows.append(raw_row)

    return raw_data_rows


def process_scenario_with_final_prompt(
    scenario: Dict[str, Any],
    data: pd.DataFrame,
    annotation_columns: List[str],
    labels: List[Any],
    final_prompt: str,
    prompt_iteration: int,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Process a single scenario using a final optimized prompt and return raw data with model predictions.
    This is used after iterative prompt improvement to get predictions with the best prompt.

    Parameters
    ----------
    scenario : Dict[str, Any]
        Dictionary containing scenario configuration parameters.
    data : pd.DataFrame
        DataFrame containing labeled data.
    annotation_columns : List[str]
        List of column names containing human annotations.
    labels : List[Any]
        List of valid labels.
    final_prompt : str
        The optimized prompt to use for predictions.
    prompt_iteration : int
        The refinement iteration that produced ``final_prompt``.
    verbose : bool, optional
        Whether to print verbose output, by default True

    Returns
    -------
    List[Dict[str, Any]]
        A list of dictionaries with raw data for each sample
    """
    # Extract data configuration from scenario
    subsample_size = scenario.get("subsample_size", 20)
    use_validation_set = scenario.get("use_validation_set", True)
    validation_size = scenario.get("validation_size", 10)
    random_state = scenario.get("random_state", 42)

    # Step 1: Get a stratified subset of samples or use full dataset
    if subsample_size == "all" or subsample_size == -1 or subsample_size == "annotated":
        # Use all labeled data
        data_subset = data
        if verbose:
            print(f"Using all labeled data: {len(data_subset)} samples")
    else:
        # Use a subset as before
        data_subset, _ = train_test_split(
            data,
            train_size=subsample_size,
            random_state=random_state,
        )

    # Step 2: Split subset into train/val if use_validation_set is True
    if use_validation_set:
        train_data, val_data = train_test_split(
            data_subset,
            test_size=validation_size,
            random_state=random_state,
        )
        if verbose:
            print(
                f"Scenario '{scenario['prompt_name']}' - Train size: {len(train_data)}, Val size: {len(val_data)}"
            )
    else:
        # Use all data for training
        train_data = data_subset
        val_data = None  # No validation set
        if verbose:
            print(
                f"Scenario '{scenario['prompt_name']}' - Train size (all data): {len(train_data)}, No validation set"
            )

    # Get other parameters from the scenario
    provider_1 = scenario["provider_llm1"]
    model_name_1 = scenario["model_name_llm1"]
    temperature_llm1 = scenario["temperature_llm1"]
    prefix_llm1 = scenario.get("prefix", None)
    # response_template = scenario.get("response_template", None)
    json_output = scenario.get("json_output", False)
    selected_fields = scenario.get("selected_fields", None)
    n_completions = scenario.get("n_completions", 1)
    majority_vote_fields = scenario.get("majority_vote_fields")
    field_valid_labels = scenario.get("field_valid_labels")
    reasoning_fields_by_vote_field = scenario.get("reasoning_fields_by_vote_field")
    null_fields_when_primary = scenario.get("null_fields_when_primary")

    # Initialize LLM client
    llm1_client = get_llm_client(
        provider=provider_1, config=config.MODEL_CONFIG[provider_1], model=model_name_1
    )

    # Use the final optimized prompt
    full_prompt = final_prompt

    # Create raw data rows
    raw_data_rows = []

    # Process train data
    train_pred_df, train_cost_info, train_totals = process_general_verbatims(
        verbatims_subset=train_data["verbatim"].tolist(),
        llm_client=llm1_client,
        model_name=model_name_1,
        prompt_template=full_prompt,
        label_field=prefix_llm1,
        temperature=temperature_llm1,
        verbose=verbose,
        json_output=json_output,
        selected_fields=selected_fields,
        valid_labels=labels,
        n_completions=n_completions,
        majority_vote_fields=majority_vote_fields,
        field_valid_labels=field_valid_labels,
        reasoning_fields_by_vote_field=reasoning_fields_by_vote_field,
        null_fields_when_primary=null_fields_when_primary,
        provider=provider_1,
    )

    # Add train data with real model predictions
    for prediction_position, (i, row) in enumerate(train_data.iterrows()):
        raw_row = {
            "sample_id": i,
            "split": "train",
            "verbatim": row["verbatim"],
            "iteration": int(prompt_iteration),
        }

        # Add human annotations
        for col in annotation_columns:
            if col in row:
                raw_row[col] = row[col]

        _attach_prediction(
            raw_row,
            train_pred_df,
            row["verbatim"],
            selected_fields,
            labels,
            i,
            "train",
            prediction_position,
        )

        raw_data_rows.append(raw_row)

    # Process validation data if available
    if val_data is not None:
        val_pred_df, val_cost_info, val_totals = process_general_verbatims(
            verbatims_subset=val_data["verbatim"].tolist(),
            llm_client=llm1_client,
            model_name=model_name_1,
            prompt_template=full_prompt,
            label_field=prefix_llm1,
            temperature=temperature_llm1,
            verbose=verbose,
            json_output=json_output,
            selected_fields=selected_fields,
            valid_labels=labels,
            n_completions=n_completions,
            majority_vote_fields=majority_vote_fields,
            field_valid_labels=field_valid_labels,
            reasoning_fields_by_vote_field=reasoning_fields_by_vote_field,
            null_fields_when_primary=null_fields_when_primary,
            provider=provider_1,
        )

        # Add validation data with real model predictions
        for prediction_position, (i, row) in enumerate(val_data.iterrows()):
            raw_row = {
                "sample_id": i,
                "split": "val",
                "verbatim": row["verbatim"],
                "iteration": int(prompt_iteration),
            }

            # Add human annotations
            for col in annotation_columns:
                if col in row:
                    raw_row[col] = row[col]

            _attach_prediction(
                raw_row,
                val_pred_df,
                row["verbatim"],
                selected_fields,
                labels,
                i,
                "validation",
                prediction_position,
            )

            raw_data_rows.append(raw_row)

    return raw_data_rows


def _run_split_json_step(
    *,
    payload: str,
    prompt_template: str,
    response_template: str,
    llm_client: Any,
    provider: str,
    model_name: str,
    temperature: float,
    label_field: str,
    reasoning_field: Optional[str],
    valid_labels: List[Any],
    n_completions: int,
    verbose: bool,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Run one structured split-pipeline step and normalize its metadata."""
    full_prompt = f"{prompt_template.rstrip()}\n\n{response_template.strip()}"
    reasoning_mapping = (
        {label_field: reasoning_field} if reasoning_field is not None else None
    )
    prediction_df, _, totals = process_general_verbatims(
        verbatims_subset=[payload],
        llm_client=llm_client,
        model_name=model_name,
        prompt_template=full_prompt,
        label_field=label_field,
        temperature=temperature,
        json_output=True,
        selected_fields=[label_field],
        valid_labels=valid_labels,
        n_completions=n_completions,
        majority_vote_fields=[label_field],
        field_valid_labels={label_field: valid_labels},
        reasoning_fields_by_vote_field=reasoning_mapping,
        verbose=verbose,
        provider=provider,
    )
    if prediction_df.empty:
        return {"Error": "The model returned no result row."}, totals
    return prediction_df.iloc[0].to_dict(), totals


def _split_interpretation_payload(
    original_verbatim: str, interpretation: Dict[str, Any]
) -> str:
    """Combine the original item with one auditable shared interpretation."""
    interpreted_question = interpretation.get("Interpreted_Question")
    interpretation_reasoning = interpretation.get("Interpretation_Reasoning")
    ambiguous = interpretation.get("Interpretation_Ambiguous")
    alternative = interpretation.get("Alternative_Interpretation")
    return (
        f"Original item:\n{original_verbatim}\n\n"
        "Shared interpretation produced in the previous stage:\n"
        f"Interpreted question: {interpreted_question}\n"
        f"Interpretation reasoning: {interpretation_reasoning}\n"
        f"Ambiguity flag (0=no, 1=yes): {ambiguous}\n"
        f"Alternative interpretation: {alternative}"
    )


def run_split_dimension_scenarios(
    scenarios: List[Dict[str, Any]],
    data: pd.DataFrame,
    dimension_configs: Dict[str, Dict[str, Any]],
    annotation_columns: List[str],
    n_runs: int = 1,
    verbose: bool = True,
    external_validation_data: Optional[pd.DataFrame] = None,
    external_validation_annotation_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Run a shared-interpretation stage followed by one call per dimension.

    Every row is interpreted once within each run.  Clarity is then rated
    first.  A Clarity label of 0 skips all secondary dimension calls and stores
    null outputs; otherwise each remaining dimension receives the same saved
    interpretation.  The returned wide table is compatible with the existing
    notebook metric pipeline.
    """
    if n_runs < 1:
        raise ValueError("n_runs must be positive.")
    if "Clarity" not in dimension_configs:
        raise KeyError("dimension_configs must contain a 'Clarity' entry.")
    if "verbatim" not in data.columns:
        raise KeyError("Training data must contain a 'verbatim' column.")
    if external_validation_data is not None:
        if not external_validation_annotation_columns:
            raise ValueError(
                "external_validation_annotation_columns is required when "
                "external_validation_data is provided."
            )
        missing_external_columns = [
            column
            for column in [
                "verbatim",
                *external_validation_annotation_columns,
            ]
            if column not in external_validation_data.columns
        ]
        if missing_external_columns:
            raise KeyError(
                "External validation data is missing columns: "
                f"{missing_external_columns}"
            )

    required_scenario_fields = {
        "prompt_name",
        "provider_interpreter",
        "model_name_interpreter",
        "temperature_interpreter",
        "provider_dimensions",
        "model_name_dimensions",
        "temperature_dimensions",
        "interpreter_prompt",
        "interpreter_response_template",
        "dimension_prompts",
        "dimension_response_templates",
    }
    all_rows: List[Dict[str, Any]] = []

    for scenario in scenarios:
        missing_scenario_fields = sorted(required_scenario_fields.difference(scenario))
        if missing_scenario_fields:
            raise KeyError(
                f"Scenario {scenario.get('prompt_name')!r} is missing fields: "
                f"{missing_scenario_fields}"
            )
        missing_dimension_prompts = [
            name
            for name in dimension_configs
            if name not in scenario["dimension_prompts"]
            or name not in scenario["dimension_response_templates"]
        ]
        if missing_dimension_prompts:
            raise KeyError(
                f"Scenario {scenario['prompt_name']!r} has no prompt/response "
                f"template for dimensions: {missing_dimension_prompts}"
            )

        subsample_size = scenario.get("subsample_size", -1)
        if subsample_size in {-1, "all", "annotated"}:
            data_subset = data.copy()
        else:
            if not isinstance(subsample_size, int) or not (
                1 <= subsample_size <= len(data)
            ):
                raise ValueError(
                    "subsample_size must be -1, 'all', 'annotated', or an "
                    "integer between 1 and the number of training rows."
                )
            data_subset, _ = train_test_split(
                data,
                train_size=subsample_size,
                random_state=scenario.get("random_state", 42),
            )

        use_external_validation = external_validation_data is not None and scenario.get(
            "evaluate_external_validation", True
        )
        if use_external_validation:
            assert external_validation_data is not None
            evaluation_sets = [
                ("train", data_subset, annotation_columns, "train:"),
                (
                    "val",
                    external_validation_data.copy(),
                    external_validation_annotation_columns or [],
                    "val:",
                ),
            ]
        elif scenario.get("use_validation_set", False):
            train_frame, validation_frame = train_test_split(
                data_subset,
                test_size=scenario.get("validation_size", 10),
                random_state=scenario.get("random_state", 42),
            )
            evaluation_sets = [
                ("train", train_frame, annotation_columns, ""),
                ("val", validation_frame, annotation_columns, ""),
            ]
        else:
            evaluation_sets = [("train", data_subset, annotation_columns, "")]

        for run_index in range(n_runs):
            interpreter_client = get_llm_client(
                provider=scenario["provider_interpreter"],
                config=config.MODEL_CONFIG[scenario["provider_interpreter"]],
                model=scenario["model_name_interpreter"],
            )
            dimension_client = get_llm_client(
                provider=scenario["provider_dimensions"],
                config=config.MODEL_CONFIG[scenario["provider_dimensions"]],
                model=scenario["model_name_dimensions"],
            )
            run_tokens = 0.0
            run_cost = 0.0
            run_calls = 0
            stored_prompt_metadata = False

            for split, frame, retained_columns, sample_prefix in evaluation_sets:
                for sample_id, source_row in frame.iterrows():
                    verbatim = source_row["verbatim"]
                    result_row: Dict[str, Any] = {
                        "sample_id": f"{sample_prefix}{sample_id}",
                        "split": split,
                        "verbatim": verbatim,
                        "iteration": 1,
                        "run": run_index + 1,
                        "prompt_name": scenario["prompt_name"],
                        "use_validation_set": (
                            use_external_validation
                            or scenario.get("use_validation_set", False)
                        ),
                        "is_best_iteration": True,
                        "interpreter_provider": scenario["provider_interpreter"],
                        "interpreter_model": scenario["model_name_interpreter"],
                        "dimension_provider": scenario["provider_dimensions"],
                        "dimension_model": scenario["model_name_dimensions"],
                    }
                    for column in retained_columns:
                        if column in source_row:
                            result_row[column] = source_row[column]

                    interpretation, interpretation_totals = _run_split_json_step(
                        payload=verbatim,
                        prompt_template=scenario["interpreter_prompt"],
                        response_template=scenario["interpreter_response_template"],
                        llm_client=interpreter_client,
                        provider=scenario["provider_interpreter"],
                        model_name=scenario["model_name_interpreter"],
                        temperature=scenario["temperature_interpreter"],
                        label_field="Interpretation_Ambiguous",
                        reasoning_field="Interpretation_Reasoning",
                        valid_labels=[0, 1],
                        n_completions=scenario.get("n_interpretation_completions", 1),
                        verbose=verbose,
                    )
                    interpretation_tokens = interpretation_totals.get(
                        "total_tokens_used", 0.0
                    )
                    interpretation_cost = interpretation_totals.get("total_cost", 0.0)
                    interpretation_calls = scenario.get(
                        "n_interpretation_completions", 1
                    )
                    run_tokens += interpretation_tokens
                    run_cost += interpretation_cost
                    run_calls += interpretation_calls

                    for field in (
                        "Interpreted_Question",
                        "Interpretation_Reasoning",
                        "Interpretation_Ambiguous",
                        "Alternative_Interpretation",
                    ):
                        result_row[field] = interpretation.get(field)
                    if interpretation.get("Error"):
                        result_row["Interpretation_Error"] = interpretation["Error"]

                    dimension_tokens = 0.0
                    dimension_cost = 0.0
                    dimension_calls = 0
                    interpretation_is_valid = interpretation.get(
                        "Interpreted_Question"
                    ) is not None and interpretation.get(
                        "Interpretation_Ambiguous"
                    ) in {
                        0,
                        1,
                    }
                    clarity_label = None

                    for dimension_name, dimension_config in dimension_configs.items():
                        label_field = dimension_config["response_label_field"]
                        reasoning_field = dimension_config["response_reasoning_field"]
                        if not interpretation_is_valid or (
                            dimension_name != "Clarity" and clarity_label == 0
                        ):
                            result_row[label_field] = None
                            result_row[reasoning_field] = None
                            continue
                        if dimension_name != "Clarity" and clarity_label is None:
                            result_row[label_field] = None
                            result_row[reasoning_field] = None
                            result_row[f"{dimension_name}_Error"] = (
                                "Skipped because Clarity did not return a valid "
                                "classification."
                            )
                            continue

                        dimension_payload = _split_interpretation_payload(
                            verbatim, interpretation
                        )
                        prediction, prediction_totals = _run_split_json_step(
                            payload=dimension_payload,
                            prompt_template=scenario["dimension_prompts"][
                                dimension_name
                            ],
                            response_template=scenario["dimension_response_templates"][
                                dimension_name
                            ],
                            llm_client=dimension_client,
                            provider=scenario["provider_dimensions"],
                            model_name=scenario["model_name_dimensions"],
                            temperature=scenario["temperature_dimensions"],
                            label_field=label_field,
                            reasoning_field=reasoning_field,
                            valid_labels=dimension_config["labels"],
                            n_completions=scenario.get("n_completions", 1),
                            verbose=verbose,
                        )
                        dimension_calls += scenario.get("n_completions", 1)
                        prediction_tokens = prediction_totals.get(
                            "total_tokens_used", 0.0
                        )
                        prediction_cost = prediction_totals.get("total_cost", 0.0)
                        dimension_tokens += prediction_tokens
                        dimension_cost += prediction_cost
                        run_tokens += prediction_tokens
                        run_cost += prediction_cost
                        run_calls += scenario.get("n_completions", 1)

                        result_row[label_field] = prediction.get("Label")
                        result_row[reasoning_field] = prediction.get(reasoning_field)
                        if prediction.get("Error"):
                            result_row[f"{dimension_name}_Error"] = prediction["Error"]
                        if dimension_name == "Clarity":
                            clarity_label = prediction.get("Label")

                    result_row["ModelPrediction"] = clarity_label
                    result_row["interpretation_tokens"] = interpretation_tokens
                    result_row["interpretation_cost"] = interpretation_cost
                    result_row["interpretation_calls"] = interpretation_calls
                    result_row["dimension_tokens"] = dimension_tokens
                    result_row["dimension_cost"] = dimension_cost
                    result_row["dimension_calls"] = dimension_calls
                    result_row["total_tokens"] = (
                        interpretation_tokens + dimension_tokens
                    )
                    result_row["total_cost"] = interpretation_cost + dimension_cost

                    if not stored_prompt_metadata:
                        result_row["prompt_template"] = scenario["interpreter_prompt"]
                        result_row["evaluated_prompt"] = (
                            scenario["interpreter_prompt"]
                            + "\n\n"
                            + scenario["interpreter_response_template"]
                        )
                        result_row["dimension_prompt_templates"] = json.dumps(
                            scenario["dimension_prompts"], ensure_ascii=False
                        )
                        stored_prompt_metadata = True
                    all_rows.append(result_row)

            if verbose:
                print(
                    f"Split scenario {scenario['prompt_name']!r}, run "
                    f"{run_index + 1}: {run_calls} calls, "
                    f"{run_tokens:.0f} tokens, estimated cost "
                    f"{run_cost:.4f}"
                )

    return pd.DataFrame(all_rows)


_CANDIDATE_REASONING_SCORES = {
    "Clarity": (0, 1),
    "Divergence": (0, 1, 2),
    "Elaboration": (0, 1),
    "Openness": (0, 1, 2),
    "Question_Restriction": (0, 1),
    "Relevance": (0, 1),
}


def _contains_classification_field(value: Any) -> bool:
    """Return whether a nested reasoning response leaks a classification field."""
    if isinstance(value, dict):
        return any(
            "classification" in str(key).casefold()
            or _contains_classification_field(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_classification_field(child) for child in value)
    return False


def _validate_candidate_reasoning_payload(payload: Dict[str, Any]) -> None:
    """Validate the phase-1 schema without selecting or inferring any label."""
    if not isinstance(payload, dict):
        raise ValueError("The candidate-reasoning response must be a JSON object.")
    if _contains_classification_field(payload):
        raise ValueError(
            "The candidate-reasoning response contains a Classification field."
        )
    shared_interpretation = payload.get("Shared_Interpretation")
    if not isinstance(shared_interpretation, str) or not shared_interpretation.strip():
        raise ValueError("Shared_Interpretation must be a non-empty string.")

    for dimension_name, scores in _CANDIDATE_REASONING_SCORES.items():
        dimension_payload = payload.get(dimension_name)
        if not isinstance(dimension_payload, dict):
            raise ValueError(
                f"Missing candidate-reasoning object for {dimension_name}."
            )
        for score in scores:
            field = f"Reasoning_for_score_{score}"
            reasoning = dimension_payload.get(field)
            if not isinstance(reasoning, str) or not reasoning.strip():
                raise ValueError(
                    f"{dimension_name}.{field} must be a non-empty string."
                )


def _run_candidate_reasoning_step(
    *,
    verbatim: str,
    codebook: str,
    llm_client: Any,
    provider: str,
    model_name: str,
    temperature: float,
    max_tokens: int,
    verbose: bool,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Generate and validate one label-free candidate-reasoning completion."""
    prompt = f"{codebook.rstrip()}\n\nEntry to analyse:\n{verbatim}"
    response_text, usage = llm_client.get_response(
        prompt=prompt,
        model=model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        verbose=verbose,
    )
    parsed = parse_llm_response(response_text, selected_fields=None)
    _validate_candidate_reasoning_payload(parsed)
    total_tokens = float(getattr(usage, "total_tokens", 0) or 0)
    total_cost = (
        openai_api_calculate_cost(usage, model_name, provider=provider)
        if usage is not None
        else 0.0
    )
    return parsed, {
        "total_tokens_used": total_tokens,
        "total_cost": float(total_cost),
    }


def _candidate_reasoning_judge_payload(
    verbatim: str,
    candidate_completions: List[Dict[str, Any]],
) -> str:
    """Build the auditable phase-2 input without exposing human annotations."""
    candidate_value: Any = (
        candidate_completions[0]
        if len(candidate_completions) == 1
        else candidate_completions
    )
    return (
        f"Original entry:\n{verbatim}\n\n"
        "Candidate reasonings produced by the first model:\n"
        f"{json.dumps(candidate_value, ensure_ascii=False, indent=2)}"
    )


def run_reasoning_judge_scenarios(
    scenarios: List[Dict[str, Any]],
    data: pd.DataFrame,
    dimension_configs: Dict[str, Dict[str, Any]],
    annotation_columns: List[str],
    n_runs: int = 1,
    verbose: bool = True,
    external_validation_data: Optional[pd.DataFrame] = None,
    external_validation_annotation_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Run label-free candidate reasoning followed by an independent LLM judge.

    Phase 1 receives the reasoning-only codebook and produces one argument for
    every possible score. Phase 2 receives the original codebook, the same
    entry, and the phase-1 output, then returns the standard wide
    reasoning/classification schema used by the notebook metrics.
    """
    if n_runs < 1:
        raise ValueError("n_runs must be positive.")
    if "Clarity" not in dimension_configs:
        raise KeyError("dimension_configs must contain a 'Clarity' entry.")
    if "verbatim" not in data.columns:
        raise KeyError("Training data must contain a 'verbatim' column.")

    if external_validation_data is not None:
        if not external_validation_annotation_columns:
            raise ValueError(
                "external_validation_annotation_columns is required when "
                "external_validation_data is provided."
            )
        missing_external_columns = [
            column
            for column in ["verbatim", *external_validation_annotation_columns]
            if column not in external_validation_data.columns
        ]
        if missing_external_columns:
            raise KeyError(
                "External validation data is missing columns: "
                f"{missing_external_columns}"
            )

    required_scenario_fields = {
        "prompt_name",
        "candidate_codebook",
        "judge_prompt",
        "judge_response_template",
        "provider_reasoner",
        "model_name_reasoner",
        "temperature_reasoner",
        "provider_judge",
        "model_name_judge",
        "temperature_judge",
    }
    classification_fields = [
        dimension["response_label_field"] for dimension in dimension_configs.values()
    ]
    selected_fields = [
        field
        for dimension in dimension_configs.values()
        for field in (
            dimension["response_reasoning_field"],
            dimension["response_label_field"],
        )
    ]
    field_valid_labels = {
        dimension["response_label_field"]: dimension["labels"]
        for dimension in dimension_configs.values()
    }
    reasoning_fields = {
        dimension["response_label_field"]: dimension["response_reasoning_field"]
        for dimension in dimension_configs.values()
    }
    secondary_output_fields = [
        field
        for name, dimension in dimension_configs.items()
        if name != "Clarity"
        for field in (
            dimension["response_reasoning_field"],
            dimension["response_label_field"],
        )
    ]
    clarity_field = dimension_configs["Clarity"]["response_label_field"]
    all_rows: List[Dict[str, Any]] = []

    for scenario in scenarios:
        missing_fields = sorted(required_scenario_fields.difference(scenario))
        if missing_fields:
            raise KeyError(
                f"Scenario {scenario.get('prompt_name')!r} is missing fields: "
                f"{missing_fields}"
            )
        if not str(scenario["candidate_codebook"]).strip():
            raise ValueError("candidate_codebook must not be empty.")
        if "{verbatim_text}" not in scenario["judge_prompt"]:
            raise ValueError("judge_prompt must contain '{verbatim_text}'.")

        subsample_size = scenario.get("subsample_size", -1)
        if subsample_size in {-1, "all", "annotated"}:
            data_subset = data.copy()
        else:
            if not isinstance(subsample_size, int) or not (
                1 <= subsample_size <= len(data)
            ):
                raise ValueError(
                    "subsample_size must be -1, 'all', 'annotated', or an "
                    "integer between 1 and the number of training rows."
                )
            data_subset, _ = train_test_split(
                data,
                train_size=subsample_size,
                random_state=scenario.get("random_state", 42),
            )

        use_external_validation = external_validation_data is not None and scenario.get(
            "evaluate_external_validation", True
        )
        if use_external_validation:
            assert external_validation_data is not None
            evaluation_sets = [
                ("train", data_subset, annotation_columns, "train:"),
                (
                    "val",
                    external_validation_data.copy(),
                    external_validation_annotation_columns or [],
                    "val:",
                ),
            ]
        elif scenario.get("use_validation_set", False):
            train_frame, validation_frame = train_test_split(
                data_subset,
                test_size=scenario.get("validation_size", 10),
                random_state=scenario.get("random_state", 42),
            )
            evaluation_sets = [
                ("train", train_frame, annotation_columns, ""),
                ("val", validation_frame, annotation_columns, ""),
            ]
        else:
            evaluation_sets = [("train", data_subset, annotation_columns, "")]

        scenario_runs = scenario.get("n_runs", n_runs)
        if not isinstance(scenario_runs, int) or scenario_runs < 1:
            raise ValueError("Each scenario's n_runs must be a positive integer.")

        for run_index in range(scenario_runs):
            reasoner_client = get_llm_client(
                provider=scenario["provider_reasoner"],
                config=config.MODEL_CONFIG[scenario["provider_reasoner"]],
                model=scenario["model_name_reasoner"],
            )
            judge_client = get_llm_client(
                provider=scenario["provider_judge"],
                config=config.MODEL_CONFIG[scenario["provider_judge"]],
                model=scenario["model_name_judge"],
            )
            stored_prompt_metadata = False
            run_calls = 0
            run_tokens = 0.0
            run_cost = 0.0

            for split, frame, retained_columns, sample_prefix in evaluation_sets:
                for sample_id, source_row in frame.iterrows():
                    verbatim = source_row["verbatim"]
                    result_row: Dict[str, Any] = {
                        "sample_id": f"{sample_prefix}{sample_id}",
                        "split": split,
                        "verbatim": verbatim,
                        "iteration": 1,
                        "run": run_index + 1,
                        "prompt_name": scenario["prompt_name"],
                        "use_validation_set": (
                            use_external_validation
                            or scenario.get("use_validation_set", False)
                        ),
                        "is_best_iteration": True,
                        "reasoner_provider": scenario["provider_reasoner"],
                        "reasoner_model": scenario["model_name_reasoner"],
                        "judge_provider": scenario["provider_judge"],
                        "judge_model": scenario["model_name_judge"],
                    }
                    for column in retained_columns:
                        if column in source_row:
                            result_row[column] = source_row[column]

                    candidate_completions: List[Dict[str, Any]] = []
                    candidate_errors = []
                    reasoner_tokens = 0.0
                    reasoner_cost = 0.0
                    n_reasoning_completions = scenario.get("n_reasoning_completions", 1)
                    if (
                        not isinstance(n_reasoning_completions, int)
                        or n_reasoning_completions < 1
                    ):
                        raise ValueError(
                            "n_reasoning_completions must be a positive integer."
                        )
                    for completion_index in range(n_reasoning_completions):
                        try:
                            candidate, totals = _run_candidate_reasoning_step(
                                verbatim=verbatim,
                                codebook=scenario["candidate_codebook"],
                                llm_client=reasoner_client,
                                provider=scenario["provider_reasoner"],
                                model_name=scenario["model_name_reasoner"],
                                temperature=scenario["temperature_reasoner"],
                                max_tokens=scenario.get("reasoner_max_tokens", 10000),
                                verbose=verbose,
                            )
                            candidate_completions.append(candidate)
                            reasoner_tokens += totals.get("total_tokens_used", 0.0)
                            reasoner_cost += totals.get("total_cost", 0.0)
                        except Exception as exc:
                            candidate_errors.append(
                                f"completion {completion_index + 1}: {exc}"
                            )
                        finally:
                            run_calls += 1

                    result_row["CandidateReasoningCompletions"] = json.dumps(
                        candidate_completions, ensure_ascii=False
                    )
                    if candidate_completions:
                        primary_candidate = candidate_completions[0]
                        result_row["Shared_Interpretation"] = primary_candidate.get(
                            "Shared_Interpretation"
                        )
                        for (
                            dimension_name,
                            scores,
                        ) in _CANDIDATE_REASONING_SCORES.items():
                            dimension_payload = primary_candidate[dimension_name]
                            normalized_dimension = dimension_name.replace("_", "")
                            for score in scores:
                                result_row[
                                    f"Candidate_{normalized_dimension}_Reasoning_{score}"
                                ] = dimension_payload[f"Reasoning_for_score_{score}"]
                    if candidate_errors:
                        result_row["CandidateReasoningErrors"] = " | ".join(
                            candidate_errors
                        )

                    judge_tokens = 0.0
                    judge_cost = 0.0
                    judge_calls = 0
                    if candidate_completions:
                        judge_payload = _candidate_reasoning_judge_payload(
                            verbatim,
                            candidate_completions,
                        )
                        full_judge_prompt = (
                            scenario["judge_prompt"].rstrip()
                            + "\n\n"
                            + scenario["judge_response_template"].strip()
                        )
                        n_judge_completions = scenario.get("n_judge_completions", 1)
                        if (
                            not isinstance(n_judge_completions, int)
                            or n_judge_completions < 1
                        ):
                            raise ValueError(
                                "n_judge_completions must be a positive integer."
                            )
                        prediction_df, _, judge_totals = process_general_verbatims(
                            verbatims_subset=[judge_payload],
                            llm_client=judge_client,
                            model_name=scenario["model_name_judge"],
                            prompt_template=full_judge_prompt,
                            label_field=clarity_field,
                            temperature=scenario["temperature_judge"],
                            json_output=True,
                            selected_fields=selected_fields,
                            valid_labels=dimension_configs["Clarity"]["labels"],
                            n_completions=n_judge_completions,
                            majority_vote_fields=classification_fields,
                            field_valid_labels=field_valid_labels,
                            reasoning_fields_by_vote_field=reasoning_fields,
                            null_fields_when_primary={0: secondary_output_fields},
                            verbose=verbose,
                            provider=scenario["provider_judge"],
                        )
                        judge_calls = n_judge_completions
                        judge_tokens = judge_totals.get("total_tokens_used", 0.0)
                        judge_cost = judge_totals.get("total_cost", 0.0)
                        prediction = (
                            prediction_df.iloc[0].to_dict()
                            if not prediction_df.empty
                            else {"Error": "The judge returned no result row."}
                        )
                        for dimension in dimension_configs.values():
                            label_field = dimension["response_label_field"]
                            reasoning_field = dimension["response_reasoning_field"]
                            result_row[label_field] = prediction.get(label_field)
                            result_row[reasoning_field] = prediction.get(
                                reasoning_field
                            )
                        result_row["ModelPrediction"] = prediction.get("Label")
                        if prediction.get("Error"):
                            result_row["JudgeError"] = prediction["Error"]
                    else:
                        result_row["ModelPrediction"] = None
                        result_row["JudgeError"] = (
                            "Judge skipped because phase 1 produced no valid "
                            "candidate-reasoning completion."
                        )
                        for dimension in dimension_configs.values():
                            result_row[dimension["response_label_field"]] = None
                            result_row[dimension["response_reasoning_field"]] = None

                    run_tokens += reasoner_tokens + judge_tokens
                    run_cost += reasoner_cost + judge_cost
                    run_calls += judge_calls
                    result_row.update(
                        {
                            "reasoner_tokens": reasoner_tokens,
                            "reasoner_cost": reasoner_cost,
                            "reasoner_calls": n_reasoning_completions,
                            "judge_tokens": judge_tokens,
                            "judge_cost": judge_cost,
                            "judge_calls": judge_calls,
                            "total_tokens": reasoner_tokens + judge_tokens,
                            "total_cost": reasoner_cost + judge_cost,
                        }
                    )
                    if not stored_prompt_metadata:
                        result_row["prompt_template"] = scenario["candidate_codebook"]
                        result_row["evaluated_prompt"] = scenario["judge_prompt"]
                        stored_prompt_metadata = True
                    all_rows.append(result_row)

            if verbose:
                print(
                    f"Reasoning/judge scenario {scenario['prompt_name']!r}, "
                    f"run {run_index + 1}: {run_calls} calls, "
                    f"{run_tokens:.0f} tokens, estimated cost {run_cost:.4f}"
                )

    return pd.DataFrame(all_rows)


def run_scenarios(
    scenarios: List[Dict[str, Any]],
    data: pd.DataFrame,
    annotation_columns: List[str],
    labels: List[Any],
    n_runs: int = 2,
    verbose: bool = True,
    refinement_annotation_columns: Optional[List[str]] = None,
    external_validation_data: Optional[pd.DataFrame] = None,
    external_validation_annotation_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Run multiple scenarios and return the detailed results DataFrame.
    This function supports both single-iteration and iterative prompt improvement modes.

    - If max_iterations <= 1: Uses process_scenario_raw() for single iteration
    - If max_iterations > 1: Uses process_scenario() for iterative prompt improvement

    Parameters
    ----------
    scenarios : List[Dict[str, Any]]
        List of scenario dictionaries.
    data : pd.DataFrame
        DataFrame containing labeled data.
    annotation_columns : List[str]
        List of column names containing human annotations.
    labels : List[Any]
        List of valid labels.
    n_runs : int, optional
        Number of runs per scenario, by default 2
    verbose : bool, optional
        Whether to print verbose output, by default True
    refinement_annotation_columns : list of str, optional
        Human columns used to construct the ground truth for LLM2 prompt
        refinement. All ``annotation_columns`` are still retained in the final
        detailed results. Rows missing a refinement annotation are excluded
        only from refinement, then classified during prompt re-evaluation.
    external_validation_data : pandas.DataFrame, optional
        Separate held-out rows to annotate with every evaluated prompt. These
        rows are never supplied to LLM2 or used to generate prompt revisions.
        When provided, they replace the random internal validation split.
    external_validation_annotation_columns : list of str, optional
        Consensus ground-truth columns retained on external validation rows.
        Required when ``external_validation_data`` is provided.

    Returns
    -------
    pd.DataFrame
        A DataFrame with detailed results from all scenarios and runs
    """
    # For storing all individual run results
    all_detailed_results = []

    # Make a copy of labeled_data to avoid modifying the original
    data = data.copy()
    if external_validation_data is not None:
        if not external_validation_annotation_columns:
            raise ValueError(
                "external_validation_annotation_columns is required when "
                "external_validation_data is provided."
            )
        missing_validation_columns = [
            column
            for column in [
                "verbatim",
                *external_validation_annotation_columns,
            ]
            if column not in external_validation_data.columns
        ]
        if missing_validation_columns:
            raise KeyError(
                "External validation data is missing columns: "
                f"{missing_validation_columns}"
            )
        external_validation_data = external_validation_data.copy()

    for scenario in scenarios:
        use_external_validation = external_validation_data is not None and scenario.get(
            "evaluate_external_validation", True
        )
        evaluation_scenario = scenario.copy()
        if use_external_validation:
            # The held-out consensus set replaces random splitting of the
            # three-annotator development data.
            evaluation_scenario["use_validation_set"] = False

        # Check if this scenario uses iterative prompt improvement
        max_iterations = scenario.get("max_iterations", 1)

        if max_iterations <= 1:
            # Single iteration mode - use the existing fast path
            for run in range(n_runs):
                raw_data_rows = process_scenario_raw(
                    scenario=evaluation_scenario,
                    data=data,
                    annotation_columns=annotation_columns,
                    labels=labels,
                    verbose=verbose,
                )

                if use_external_validation:
                    assert external_validation_data is not None
                    assert external_validation_annotation_columns is not None
                    validation_scenario = evaluation_scenario.copy()
                    validation_scenario["subsample_size"] = -1
                    validation_rows = process_scenario_raw(
                        scenario=validation_scenario,
                        data=external_validation_data,
                        annotation_columns=(external_validation_annotation_columns),
                        labels=labels,
                        verbose=verbose,
                    )
                    for row in raw_data_rows:
                        row["sample_id"] = f"train:{row['sample_id']}"
                    for row in validation_rows:
                        row["sample_id"] = f"val:{row['sample_id']}"
                        row["split"] = "val"
                    raw_data_rows.extend(validation_rows)

                # Store prompt metadata once instead of duplicating a large
                # prompt on every sample row.
                prompt_template = scenario["template"]
                evaluated_prompt = _compose_evaluated_prompt(scenario)

                # Add run information to each row
                for row_position, row in enumerate(raw_data_rows):
                    row["run"] = run + 1
                    row["prompt_name"] = scenario["prompt_name"]
                    row["use_validation_set"] = use_external_validation or scenario.get(
                        "use_validation_set", True
                    )
                    row["is_best_iteration"] = True
                    if run == 0 and row_position == 0:
                        row["prompt_template"] = prompt_template
                        row["evaluated_prompt"] = evaluated_prompt
                    all_detailed_results.append(row)
        else:
            # Iterative prompt improvement mode
            if verbose:
                print(
                    f"\n=== Running iterative prompt improvement for scenario '{scenario['prompt_name']}' ==="
                )

            # Run the iterative improvement process once to get all iteration results
            refinement_columns = refinement_annotation_columns or annotation_columns
            if refinement_annotation_columns is None:
                # Preserve the historical behavior for existing callers. New
                # multi-output workflows can opt into a separate, validated
                # set of primary annotation columns below.
                refinement_data = data
            else:
                missing_refinement_columns = [
                    column
                    for column in refinement_columns
                    if column not in data.columns
                ]
                if missing_refinement_columns:
                    raise KeyError(
                        "Missing refinement annotation columns: "
                        f"{missing_refinement_columns}"
                    )
                refinement_data = data.dropna(subset=refinement_columns).copy()
                if refinement_data.empty:
                    raise ValueError(
                        "No rows have complete annotations for prompt refinement."
                    )

            iteration_rows, best_prompt_info = process_scenario(
                scenario=evaluation_scenario,
                labeled_data=refinement_data,
                annotation_columns=refinement_columns,
                labels=labels,
                epsilon=0.2,
                verbose=verbose,
            )

            if not iteration_rows:
                raise ValueError(
                    f"Prompt refinement for {scenario['prompt_name']!r} did not "
                    "produce an evaluated iteration."
                )

            # Re-evaluate every prompt that was actually produced. If the
            # refinement loop stopped early, no synthetic extra iterations are
            # added here.
            for iteration_info in iteration_rows:
                iteration_num = int(iteration_info["iteration"])
                current_prompt = iteration_info.get("evaluated_prompt")
                prompt_template = iteration_info.get("prompt_template")
                if not current_prompt or not prompt_template:
                    raise ValueError(
                        f"Prompt refinement iteration {iteration_num} for "
                        f"{scenario['prompt_name']!r} is missing its prompt text."
                    )
                is_best_iteration = bool(iteration_info.get("is_best_iteration", False))

                # Run this iteration's prompt multiple times
                for run in range(n_runs):
                    if verbose:
                        print(
                            f"\n--- Running iteration {iteration_num}, run {run + 1}/{n_runs} ---"
                        )

                    # Use the current iteration's prompt
                    raw_data_rows = process_scenario_with_final_prompt(
                        scenario=evaluation_scenario,
                        data=data,
                        annotation_columns=annotation_columns,
                        labels=labels,
                        final_prompt=current_prompt,
                        prompt_iteration=iteration_num,
                        verbose=verbose,
                    )

                    if use_external_validation:
                        assert external_validation_data is not None
                        assert external_validation_annotation_columns is not None
                        validation_scenario = evaluation_scenario.copy()
                        validation_scenario["subsample_size"] = -1
                        validation_rows = process_scenario_with_final_prompt(
                            scenario=validation_scenario,
                            data=external_validation_data,
                            annotation_columns=(external_validation_annotation_columns),
                            labels=labels,
                            final_prompt=current_prompt,
                            prompt_iteration=iteration_num,
                            verbose=verbose,
                        )
                        for row in raw_data_rows:
                            row["sample_id"] = f"train:{row['sample_id']}"
                        for row in validation_rows:
                            row["sample_id"] = f"val:{row['sample_id']}"
                            row["split"] = "val"
                        raw_data_rows.extend(validation_rows)

                    # Add run and iteration information to each row
                    for row_position, row in enumerate(raw_data_rows):
                        row["run"] = run + 1
                        row["prompt_iteration"] = iteration_num
                        row["prompt_name"] = scenario["prompt_name"]
                        row["use_validation_set"] = (
                            use_external_validation
                            or scenario.get("use_validation_set", True)
                        )
                        row["best_accuracy"] = best_prompt_info["best_accuracy"]
                        row["total_iterations"] = len(iteration_rows)
                        row["is_best_iteration"] = is_best_iteration
                        if run == 0 and row_position == 0:
                            row["prompt_template"] = prompt_template
                            row["evaluated_prompt"] = current_prompt
                        all_detailed_results.append(row)

    # Create DataFrame from the results
    detailed_results_df = pd.DataFrame(all_detailed_results)

    # Print the columns to debug
    if verbose:
        print("\nColumns in detailed_results_df:")
        print(detailed_results_df.columns.tolist())

    return detailed_results_df
