"""
Module for handling analysis functionality in the Streamlit app.
"""

import streamlit as st
import pandas as pd
import io
import json
import math
from datetime import datetime
from typing import Any, Optional, Sequence, Tuple

from qualitative_analysis import (
    parse_llm_response,
    openai_api_calculate_cost,
    clean_and_normalize,
    sanitize_dataframe,
)
from qualitative_analysis.notebooks_functions import majority_vote

from streamlit_app.prompt_construction import (
    build_data_format_description,
    construct_prompt,
)
from streamlit_app.evaluation_mappings import clear_evaluation_result_cache


ANNOTATION_EVALUATION_PREFIX = "annotation_"


def _sync_choice_widget_state(
    *,
    widget_key: str,
    valid_options: Sequence[Any],
    default_value: Optional[Any] = None,
) -> None:
    """
    Keep a keyed single-choice widget aligned with its current option list.
    """
    if not valid_options:
        st.session_state.pop(widget_key, None)
        return

    resolved_default = (
        default_value if default_value in valid_options else valid_options[0]
    )
    current_value = st.session_state.get(widget_key)
    if current_value not in valid_options:
        st.session_state[widget_key] = resolved_default


def format_value_for_prompt(value: Any) -> Any:
    """
    Format a value for display in the prompt.
    Converts float values to integers if they represent whole numbers.

    Args:
        value: The value to format

    Returns:
        Formatted value as string or original value
    """
    if pd.isna(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _request_options(app_instance: Any) -> dict:
    """Pass the UI settings explicitly: provider clients do not all read the app."""
    return {
        "temperature": getattr(app_instance, "temperature", 0.0),
        "max_tokens": getattr(app_instance, "max_tokens", 5000),
    }


def _label_fields(app_instance: Any) -> list:
    mappings = getattr(app_instance, "evaluation_mappings", []) or []
    fields = [mapping["llm_field"] for mapping in mappings]
    fields += [
        field
        for field, values in (getattr(app_instance, "field_enums", {}) or {}).items()
        if values
    ]
    fields += [
        field
        for field, kind in (getattr(app_instance, "field_types", {}) or {}).items()
        if kind in {"number", "integer", "boolean"}
    ]
    primary = getattr(app_instance, "primary_label_field", None)
    if primary:
        fields.append(primary)
    legacy = getattr(app_instance, "label_column", None)
    if legacy:
        fields.append(legacy)
    return list(
        dict.fromkeys(
            field for field in fields if field in app_instance.selected_fields
        )
    )


def _same_label(left: Any, right: Any) -> bool:
    if str(left).strip() == str(right).strip():
        return True
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return False


def _apply_label_gate(parsed: dict, app_instance: Any) -> set:
    primary = getattr(app_instance, "primary_label_field", None)
    nulled = set()
    for value, fields in (
        getattr(app_instance, "null_fields_when_primary", {}) or {}
    ).items():
        if (
            primary
            and parsed.get(primary) is not None
            and _same_label(parsed[primary], value)
        ):
            for field in fields:
                parsed[field] = None
                nulled.add(field)
    return nulled


def _validate_response(parsed: dict, app_instance: Any) -> dict:
    """Validate exact labels rather than extracting arbitrary digits from prose."""
    parsed = dict(parsed)
    if not parsed or all(value is None for value in parsed.values()):
        raise ValueError("The response contains no requested fields.")
    gated = _apply_label_gate(parsed, app_instance)
    types = dict(getattr(app_instance, "field_types", {}) or {})
    for mapping in getattr(app_instance, "evaluation_mappings", []) or []:
        types[mapping["llm_field"]] = {
            "Integer": "integer",
            "Float": "number",
            "Text": "string",
        }.get(mapping["label_type"], "string")
    enums = getattr(app_instance, "field_enums", {}) or {}
    for field in app_instance.selected_fields:
        value = parsed.get(field)
        if field in gated:
            continue
        if value is None:
            raise ValueError(f"Missing required field: {field}.")
        kind = types.get(field)
        if kind in {"number", "integer"}:
            if isinstance(value, bool):
                raise ValueError(f"{field}: a boolean is not a numeric label.")
            number = float(value)
            if not math.isfinite(number) or (
                kind == "integer" and not number.is_integer()
            ):
                raise ValueError(f"{field}: invalid {kind} value {value!r}.")
            value = int(number) if kind == "integer" else number
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{field}: expected a boolean.")
        elif kind == "string" and isinstance(value, (dict, list)):
            raise ValueError(f"{field}: expected a scalar string.")
        allowed = enums.get(field) or []
        if allowed:
            matches = [label for label in allowed if _same_label(value, label)]
            if not matches:
                raise ValueError(
                    f"{field}: {value!r} is outside allowed labels {allowed!r}."
                )
            value = matches[0]
        parsed[field] = value
    return parsed


def _combine_completions(
    completions: list, app_instance: Any, failed_count: int = 0
) -> dict:
    """Vote per label field; retain a supporting explanation, plus all raw answers."""
    if not completions:
        raise ValueError("No valid completion was received.")
    label_fields = _label_fields(app_instance)
    primary = getattr(app_instance, "primary_label_field", None) or (
        label_fields[0] if label_fields else None
    )
    requested = len(completions) + failed_count
    if primary:
        primary_votes = [completion.get(primary) for completion in completions]
        winner = majority_vote(primary_votes)
        if winner is None or (
            failed_count and primary_votes.count(winner) <= requested // 2
        ):
            raise ValueError(
                "No majority of the requested completions survived the failures."
            )
        result = dict(
            next(
                completion
                for completion in completions
                if _same_label(completion.get(primary), winner)
            )
        )
    else:
        if failed_count:
            raise ValueError("Cannot form a vote without configured label fields.")
        result = dict(completions[0])
    explicit_reasoning = (
        getattr(app_instance, "reasoning_fields_by_vote_field", {}) or {}
    )
    for field in label_fields:
        # None is an intentional vote for gated dimensions, not an absent completion.
        values = [completion.get(field) for completion in completions]
        winner = majority_vote(values)
        if failed_count and values.count(winner) <= requested // 2:
            winner = None
        result[field] = winner
        reasoning_candidates = [field + "_Reasoning", field + "_reasoning"]
        if field in explicit_reasoning:
            reasoning_candidates.append(explicit_reasoning[field])
        # Pair common dimension-specific reasoning names with their voted label.
        for suffix in ("Classification", "classification", "Label", "label"):
            if field.endswith(suffix):
                prefix = field[: -len(suffix)]
                reasoning_candidates.extend(
                    (prefix + "Reasoning", prefix + "reasoning")
                )
        for reasoning in reasoning_candidates:
            if reasoning not in result:
                continue
            result[reasoning] = next(
                (
                    completion.get(reasoning)
                    for completion in completions
                    if _same_label(completion.get(field), winner)
                    and completion.get(reasoning)
                ),
                None,
            )
    _apply_label_gate(result, app_instance)
    return result


def _usage_record(usage: Any) -> dict:
    if isinstance(usage, dict):
        return usage
    if hasattr(usage, "model_dump"):
        return usage.model_dump()
    if hasattr(usage, "__dict__"):
        return vars(usage)
    return {}


def _remaining_data(app_instance: Any, previous: pd.DataFrame) -> pd.DataFrame:
    """Recover unprocessed/failed source rows without relying on result indexes."""
    original = getattr(app_instance, "original_data", None)
    if original is None:
        raise ValueError("Original data is required to identify remaining rows safely.")
    if not original.index.is_unique:
        raise ValueError("Source row indexes must be unique.")
    if "_source_index" not in previous.columns:
        raise ValueError(
            "These results lack source row IDs. Re-run Step 6 before annotating remaining data."
        )
    succeeded = previous
    if "annotation_status" in previous.columns:
        succeeded = previous[previous["annotation_status"] == "ok"]
    remaining = original.loc[~original.index.isin(succeeded["_source_index"])].copy()
    selected = app_instance.selected_columns
    processed = remaining[selected].rename(columns=app_instance.column_renames)
    for column in getattr(app_instance, "text_columns", []) or []:
        if column in processed:
            if getattr(app_instance, "ascii_normalization", False):
                processed[column] = clean_and_normalize(processed[column])
            else:
                processed[column] = processed[column].map(
                    lambda value: value.strip() if isinstance(value, str) else value
                )
    processed = sanitize_dataframe(processed)
    for column in app_instance.annotation_columns:
        if column in remaining and column not in processed:
            processed[column] = remaining[column]
    return processed


def _process_data_with_llm(
    app_instance: Any,
    data_to_process: pd.DataFrame,
    debug_mode: bool = False,
    run_number: int = 1,
) -> Tuple[pd.DataFrame, bool]:
    """Run repeated completions per entry, keeping raw answers and failed rows."""
    if not data_to_process.index.is_unique:
        raise ValueError("Source row indexes must be unique.")
    n_completions = int(getattr(app_instance, "n_completions", 1))
    if n_completions < 1:
        raise ValueError("n_completions must be at least one.")
    if n_completions > 1 and not _label_fields(app_instance):
        raise ValueError(
            "Configure label fields (evaluation mappings, numeric types, or allowed values) before requesting completion voting."
        )
    results = []
    progress_bar = st.progress(0)
    total = len(data_to_process)
    failure_count = 0
    early_stop = False
    description = build_data_format_description(app_instance.column_descriptions)
    st.session_state["data_format_description"] = description
    for position, (idx, row) in enumerate(data_to_process.iterrows()):
        combined = row.to_dict()
        source_data = getattr(app_instance, "original_data", None)
        if source_data is None:
            source_data = app_instance.data
        for column in app_instance.annotation_columns:
            if (
                column not in combined
                and source_data is not None
                and column in source_data
                and idx in source_data.index
            ):
                combined[column] = source_data.loc[idx, column]
        combined.update(
            {
                "_source_index": idx,
                "run": run_number,
                "model": app_instance.selected_model,
                "provider": getattr(app_instance, "selected_provider", None),
                "temperature": _request_options(app_instance)["temperature"],
                "max_tokens": _request_options(app_instance)["max_tokens"],
                "n_completions": n_completions,
            }
        )
        completion_records = []
        valid_completions = []
        for completion_number in range(1, n_completions + 1):
            record: dict[str, Any] = {
                "completion": completion_number,
                "raw_response": None,
                "usage": {},
                "error": None,
            }
            try:
                selected = [
                    app_instance.column_renames.get(column, column)
                    for column in app_instance.selected_columns
                ]
                missing = [column for column in selected if column not in row]
                if missing:
                    raise ValueError(f"Prompt columns missing from the row: {missing}")
                entry = "\n".join(
                    f"{column}: {format_value_for_prompt(row[column])}"
                    for column in selected
                )
                prompt = construct_prompt(
                    data_format_description=description,
                    entry_text=entry,
                    codebook=app_instance.codebook,
                    examples=app_instance.examples,
                    instructions="You are an assistant that evaluates data entries.",
                    selected_fields=app_instance.selected_fields,
                    output_format_example={
                        field: "Your rating here"
                        for field in app_instance.selected_fields
                    },
                )
                combined["request_prompt"] = prompt
                if debug_mode:
                    st.code(prompt)
                response, usage = app_instance.llm_client.get_response(
                    prompt=prompt,
                    model=app_instance.selected_model,
                    app_instance=app_instance,
                    verbose=False,
                    **_request_options(app_instance),
                )
                record["raw_response"] = response
                record["usage"] = _usage_record(usage)
                parsed = _validate_response(
                    parse_llm_response(response, app_instance.selected_fields),
                    app_instance,
                )
                record["parsed"] = parsed
                valid_completions.append(parsed)
            except Exception as exc:
                record["error"] = str(exc)
            completion_records.append(record)
        errors = [record["error"] for record in completion_records if record["error"]]
        try:
            combined.update(
                _combine_completions(
                    valid_completions, app_instance, failed_count=len(errors)
                )
            )
            combined["annotation_status"] = "ok"
            combined["annotation_error"] = "; ".join(errors) if errors else None
        except ValueError as exc:
            combined.update({field: None for field in app_instance.selected_fields})
            combined["annotation_status"] = "error"
            combined["annotation_error"] = "; ".join([str(exc), *errors])
            failure_count += 1
            st.error(f"Row {idx}: {combined['annotation_error']}")
        combined["n_completions_valid"] = len(valid_completions)
        combined["completion_records"] = json.dumps(
            completion_records, ensure_ascii=False, default=str
        )
        combined["raw_response"] = json.dumps(
            [r["raw_response"] for r in completion_records], ensure_ascii=False
        )
        combined["usage"] = json.dumps(
            [r["usage"] for r in completion_records], default=str
        )
        results.append(combined)
        # Preserve progress on each row for download/recovery on UI reruns.
        st.session_state["partial_results_df"] = pd.DataFrame(results)
        progress_bar.progress((position + 1) / total)
        # A short grace period avoids abandoning a run on its first isolated failure.
        if position + 1 >= min(5, total) and failure_count / (position + 1) > 0.20:
            early_stop = True
            st.error(
                "Run stopped: more than 20% of attempted rows failed. Partial results and raw responses are retained."
            )
            break
    return pd.DataFrame(results), early_stop


def _process_multiple_runs(
    app_instance: Any,
    data_to_process: pd.DataFrame,
    n_runs: int,
    debug_mode: bool = False,
    is_remaining_data: bool = False,
) -> Tuple[pd.DataFrame, bool]:
    """
    Process the same data across multiple runs for consistency analysis.

    This function calls `_process_data_with_llm` `n_runs` times on the
    same `data_to_process` and concatenates the results to allow
    downstream consistency / reliability analysis of LLM outputs.

    If any run triggers early stopping, the loop is interrupted and no
    further runs are executed.

    Args:
        app_instance: The QualitativeAnalysisApp instance.
        data_to_process: DataFrame containing the rows to process.
        n_runs: Number of runs to execute on the same data.
        debug_mode: Whether to show constructed prompts for debugging.
        is_remaining_data: Currently unused in the implementation.
            Reserved for potential future use to distinguish runs on
            remaining data (Step 8) from runs on the main data (Step 6).

    Returns:
        A tuple (combined_results_df, early_stop) where:
            - combined_results_df: DataFrame with results from all
              completed runs (may be partial if early stopping occurs).
            - early_stop: True if at least one run was stopped early
              due to a high parse failure rate, False otherwise.
    """
    all_results = []
    early_stop = False
    if n_runs < 1:
        raise ValueError("n_runs must be at least one.")

    for run in range(1, n_runs + 1):
        st.info(f"Processing run {run} of {n_runs}...")

        # Process the data for this run
        run_results_df, early_stop = _process_data_with_llm(
            app_instance, data_to_process, debug_mode, run_number=run
        )
        all_results.append(run_results_df)
        st.session_state["partial_results_df"] = pd.concat(
            all_results, ignore_index=True
        )
        if early_stop:
            break

    # Combine all runs into a single DataFrame
    combined_results_df = (
        pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()
    )

    return combined_results_df, early_stop


def run_analysis(
    app_instance: Any,
    analyze_remaining: bool = False,
    previous_results_df: Optional[pd.DataFrame] = None,
) -> Optional[pd.DataFrame]:
    """
    Run the LLM-based analysis on the dataset (Step 6 or Step 8).

    When `analyze_remaining=False` (default), this runs Step 6 on the
    main processed data. When `analyze_remaining=True`, this runs Step 8
    on the remaining (unprocessed) data.

    Internally, `_process_data_with_llm` and `_process_multiple_runs`
    may stop early if more than 20% of the LLM responses cannot be parsed.
    In that case, partial results are still returned.

    Args:
        app_instance: The QualitativeAnalysisApp instance.
        analyze_remaining: Whether to analyze remaining data (Step 8)
            instead of the main data (Step 6).
        previous_results_df: Optional previous results DataFrame for Step 8.
            If None, the function will try to retrieve it from the session
            state (results from Step 6).

    Returns:
        The final results DataFrame (possibly partial if early stopping
        occurred), or None if the analysis was not run.
    """
    if analyze_remaining:
        st.markdown(
            "### Step 8: Run Analysis on Remaining Data", unsafe_allow_html=True
        )
        with st.expander("Show/hide details of step 8", expanded=True):
            # ------------------------------------------------------------------
            # Validate that we have the necessary data, codebook, fields, etc.
            # ------------------------------------------------------------------
            if app_instance.processed_data is None or app_instance.processed_data.empty:
                st.warning("No processed data. Please go to Step 2.")
                return None

            if not app_instance.codebook.strip():
                st.warning("Please provide a codebook in Step 3.")
                return None

            if not app_instance.selected_fields:
                st.warning("Please specify the fields to extract in Step 4.")
                return None

            if not app_instance.llm_client or not app_instance.selected_model:
                st.warning("Please configure the model in Step 5.")
                return None

            # ------------------------------------------------------------------
            # Build the data format description for the prompt
            # ------------------------------------------------------------------
            data_format_description = build_data_format_description(
                app_instance.column_descriptions
            )
            st.session_state["data_format_description"] = data_format_description

            # ------------------------------------------------------------------
            # For Step 8: Check for previous results and identify remaining data
            # ------------------------------------------------------------------
            # Check if we have results from Step 6
            if previous_results_df is None:
                previous_results_df = st.session_state.get("results_df")
                if previous_results_df is None:
                    st.warning("No results from Step 6. Please run Step 6 first.")
                    return None

            # ------------------------------------------------------------------
            # RUN SELECTION FOR STEP 8
            # ------------------------------------------------------------------
            # Check if we have multiple runs from Step 6
            if "run" in previous_results_df.columns:
                available_runs = sorted(previous_results_df["run"].unique())

                if len(available_runs) > 1:
                    st.subheader("Select Run for Remaining Data Analysis")
                    st.markdown(
                        """
                        Since you ran the analysis using multiple runs on the 
                        manually annotated data, you now need to choose which run's predictions you want to
                        keep for the already processed data.
                        
                        This will not impact the results of the remaining data analysis,
                        as the remaining data will be processed using the same model and configuration.
                        
                        It will only affect the results of the already processed data,
                        so you can choose the run that presented the best results.
                        """
                    )

                    # Create run summary for user decision
                    run_summaries = []
                    for run_id in available_runs:
                        run_data = previous_results_df[
                            previous_results_df["run"] == run_id
                        ]
                        run_summaries.append(
                            {"Run": f"Run {run_id}", "Samples": len(run_data)}
                        )

                    # Let user select which run to use
                    col1, col2 = st.columns([2, 1])

                    with col1:
                        _sync_choice_widget_state(
                            widget_key="step8_selected_run",
                            valid_options=available_runs,
                            default_value=available_runs[0],
                        )
                        selected_run = st.selectbox(
                            "Choose which run to use for remaining data annotation:",
                            options=available_runs,
                            format_func=lambda x: f"Run {x}",
                            key="step8_selected_run",
                        )

                    with col2:
                        # Show some basic info about the selected run
                        selected_run_data = previous_results_df[
                            previous_results_df["run"] == selected_run
                        ]
                        st.metric("Selected Run Samples", len(selected_run_data))

                    # Filter previous results to only include the selected run
                    previous_results_df = selected_run_data.copy()

                    st.success(
                        f"✅ **Run {selected_run} selected** for remaining data annotation"
                    )

                    # Add some spacing before the next section
                    st.markdown("---")
                else:
                    # Only one run available
                    st.info(
                        f"Using results from the single run in Step 6 ({len(previous_results_df)} samples)"
                    )
            else:
                # No run column (legacy data or single run without run tracking)
                st.info(
                    f"Using results from Step 6 ({len(previous_results_df)} samples)"
                )

            # Get the original full dataset (before annotation filtering)
            original_data = app_instance.original_data
            if original_data is None:
                # If original_data is not available, use the processed_data as fallback
                original_data = app_instance.processed_data
                st.warning(
                    "Original unfiltered data not found. Using filtered data instead."
                )

            try:
                data_subset = _remaining_data(app_instance, previous_results_df)
            except ValueError as exc:
                st.error(str(exc))
                return None
            if data_subset.empty:
                st.success(
                    "All source rows have successful results. No remaining data to annotate."
                )
                return previous_results_df
            st.info(
                f"{len(data_subset)} source rows remain, including any previously failed rows."
            )

            # ------------------------------------------------------------------
            # Let user pick how many rows to process
            # ------------------------------------------------------------------
            st.subheader("Choose how many rows to analyze")

            process_options = ["All remaining rows", "Subset of remaining rows"]
            radio_key = "remaining_process_option_radio"
            input_key = "remaining_num_rows_input"

            selected_option = st.radio(
                "Process:", process_options, index=0, key=radio_key
            )

            num_rows = len(data_subset)
            if selected_option == process_options[1]:  # "Subset of remaining rows"
                num_rows = st.number_input(
                    "Number of rows to process:",
                    min_value=1,
                    max_value=len(data_subset),
                    value=min(10, len(data_subset)),
                    step=1,
                    key=input_key,
                )

            # ------------------------------------------------------------------
            # Cost Estimation button (optional, for one entry)
            # ------------------------------------------------------------------
            button_key = "remaining_estimate_price_button"
            if st.button(
                "Estimate price before analysis (will run on one entry)", key=button_key
            ):
                # Just process the first row for cost estimation
                first_entry = data_subset.iloc[0]
                # Build the text from the selected (renamed) columns in the original order
                entry_text_str = ""
                # Get the list of renamed columns from the selected columns only
                selected_renamed_cols = [
                    app_instance.column_renames.get(col, col)
                    for col in app_instance.selected_columns
                ]
                for col in selected_renamed_cols:
                    if col in data_subset.columns:
                        entry_text_str += (
                            f"{col}: {format_value_for_prompt(first_entry[col])}\n"
                        )
                # Remove trailing newline
                if entry_text_str.endswith("\n"):
                    entry_text_str = entry_text_str[:-1]

                # Construct the prompt
                prompt = construct_prompt(
                    data_format_description=data_format_description,
                    entry_text=entry_text_str,
                    codebook=app_instance.codebook,
                    examples=app_instance.examples,
                    instructions="You are an assistant that evaluates data entries.",
                    selected_fields=app_instance.selected_fields,
                    output_format_example={
                        field: "Sample text" for field in app_instance.selected_fields
                    },
                )

                try:
                    response, usage = app_instance.llm_client.get_response(
                        prompt=prompt,
                        model=app_instance.selected_model,
                        app_instance=app_instance,
                        **_request_options(app_instance),
                    )
                    cost_for_one = openai_api_calculate_cost(
                        usage,
                        app_instance.selected_model,
                        provider=getattr(app_instance, "selected_provider", None),
                    )
                    total_cost_estimate = (
                        cost_for_one
                        * num_rows
                        * int(getattr(app_instance, "n_completions", 1))
                    )

                    st.info(
                        f"Estimated cost for processing one entry: ${cost_for_one:.4f}"
                    )
                    st.info(
                        f"Estimated total cost for {num_rows} entries: ${total_cost_estimate:.4f}"
                    )

                    st.session_state["cost_for_one"] = cost_for_one
                    st.session_state["total_cost_estimate"] = total_cost_estimate

                except Exception as e:
                    st.error(f"Error estimating cost: {e}")

            # ------------------------------------------------------------------
            # Debug mode (to show the constructed prompt for each row)
            # ------------------------------------------------------------------
            debug_key = "remaining_debug_mode_checkbox"
            debug_mode = st.checkbox(
                "Show constructed prompt for debugging",
                value=False,
                key=debug_key,
            )

            # ------------------------------------------------------------------
            # Run Analysis
            # ------------------------------------------------------------------
            button_text = "Run Analysis on Remaining Data"
            button_key = "run_remaining_analysis_button"

            if st.button(button_text, key=button_key):
                st.info("Processing entries...")

                # Prepare data to process
                data_to_process = data_subset.head(num_rows)

                # Get the selected run number for consistency (default to 1 if not available)
                selected_run_number = st.session_state.get("step8_selected_run", 1)

                # Process the data using the shared helper function with the selected run number
                results_df, early_stop = _process_data_with_llm(
                    app_instance,
                    data_to_process,
                    debug_mode,
                    run_number=selected_run_number,
                )

                # For Step 8: Combine with previous results
                combined_results_df = pd.concat(
                    [previous_results_df, results_df], ignore_index=True
                )
                combined_results_df = combined_results_df.drop_duplicates(
                    "_source_index", keep="last"
                )

                # Update the session state with the combined results
                app_instance.results = combined_results_df.to_dict("records")
                st.session_state["results"] = app_instance.results
                st.session_state["results_df"] = combined_results_df
                clear_evaluation_result_cache(
                    st.session_state, prefix=ANNOTATION_EVALUATION_PREFIX
                )

                if not early_stop:
                    st.success("Analysis of remaining data completed!")

                # Display the new results
                st.subheader("New Results")
                st.dataframe(results_df.head())

                # Display the combined results
                st.subheader("Combined Results (Step 6 + Step 8)")
                st.dataframe(combined_results_df.head())

                # Show statistics about the combined results
                st.subheader("Analysis Statistics")

                # Get total rows from original data if available, otherwise use processed_data
                if app_instance.original_data is not None:
                    total_rows = len(app_instance.original_data)
                    annotated_rows = len(app_instance.processed_data)
                    non_annotated_rows = total_rows - annotated_rows
                else:
                    total_rows = len(app_instance.processed_data)
                    annotated_rows = total_rows
                    non_annotated_rows = 0

                analyzed_rows = len(combined_results_df)

                st.info(f"Total rows in original dataset: {total_rows}")
                if app_instance.annotation_columns:
                    st.info(f"- Annotated rows: {annotated_rows}")
                    st.info(f"- Non-annotated rows: {non_annotated_rows}")
                st.info(
                    f"Total rows analyzed by LLM: {analyzed_rows} ({analyzed_rows/total_rows*100:.1f}% of total dataset)"
                )

                # Optional: Provide a download button for combined results
                filename_input = st.text_input(
                    "**Enter a filename for your combined results:**",
                    value=f"complete_analysis_results_{datetime.now():%Y%m%d_%H%M%S_%f}.xlsx",
                    key="combined_results_filename_input",
                )
                if not filename_input.endswith(".xlsx"):
                    filename_input += ".xlsx"

                output = io.BytesIO()
                with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                    combined_results_df.to_excel(
                        writer, index=False, sheet_name="Results"
                    )
                data_xlsx = output.getvalue()

                st.download_button(
                    label="💾 **Download Combined Results as Excel**",
                    data=data_xlsx,
                    file_name=filename_input,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="download_combined_results_button",
                )

                return combined_results_df
    else:
        st.markdown("### Step 6: Run Analysis", unsafe_allow_html=True)
        with st.expander("Show/hide details of step 6", expanded=True):
            # ------------------------------------------------------------------
            # Validate that we have the necessary data, codebook, fields, etc.
            # ------------------------------------------------------------------
            if app_instance.processed_data is None or app_instance.processed_data.empty:
                st.warning("No processed data. Please go to Step 2.")
                return None

            if not app_instance.codebook.strip():
                st.warning("Please provide a codebook in Step 3.")
                return None

            if not app_instance.selected_fields:
                st.warning("Please specify the fields to extract in Step 4.")
                return None

            if not app_instance.llm_client or not app_instance.selected_model:
                st.warning("Please configure the model in Step 5.")
                return None

            # ------------------------------------------------------------------
            # Build the data format description for the prompt
            # ------------------------------------------------------------------
            data_format_description = build_data_format_description(
                app_instance.column_descriptions
            )
            st.session_state["data_format_description"] = data_format_description

            # For Step 6: Use the full processed data
            data_subset = app_instance.processed_data

            # ------------------------------------------------------------------
            # Let user pick how many rows to process
            # ------------------------------------------------------------------
            st.subheader("Choose how many rows to analyze")

            process_options = ["All rows", "Subset of rows"]
            radio_key = "process_option_radio"
            input_key = "num_rows_input"

            selected_option = st.radio(
                "Process:", process_options, index=0, key=radio_key
            )

            num_rows = len(data_subset)
            if selected_option == process_options[1]:  # "Subset of rows"
                num_rows = st.number_input(
                    "Number of rows to process:",
                    min_value=1,
                    max_value=len(data_subset),
                    value=min(10, len(data_subset)),
                    step=1,
                    key=input_key,
                )

            # ------------------------------------------------------------------
            # Multiple runs configuration
            # ------------------------------------------------------------------
            st.subheader("Multiple Runs Configuration")
            st.markdown(
                """
                **Why multiple runs?** Since LLM outputs can vary between runs, running the same analysis 
                multiple times helps assess the consistency and reliability of the model's predictions. 
                This is especially important for research purposes where you want to report robust metrics.
                """
            )

            n_runs = st.number_input(
                "Number of runs:",
                min_value=1,
                max_value=10,
                value=3,
                step=1,
                key="n_runs_input",
                help="Number of times to run the analysis on the same data. More runs provide better consistency estimates but increase cost.",
            )
            app_instance.n_runs = int(n_runs)
            n_completions = st.number_input(
                "Completions per question within each run:",
                min_value=1,
                max_value=10,
                value=int(getattr(app_instance, "n_completions", 1)),
                step=1,
                key="n_completions_input",
                help="Vote separately on each label field. Ties use the first tied completion, matching the notebooks. All responses are saved.",
            )
            app_instance.n_completions = int(n_completions)
            st.caption(
                f"Planned calls: {num_rows} questions × {n_runs} runs × {n_completions} completions = {num_rows * n_runs * n_completions}."
            )

            # ------------------------------------------------------------------
            # Cost Estimation button (optional, for one entry)
            # ------------------------------------------------------------------
            button_key = "estimate_price_button"
            if st.button(
                "Estimate price before analysis (will run on one entry)", key=button_key
            ):
                # Just process the first row for cost estimation
                first_entry = data_subset.iloc[0]
                # Build the text from the selected (renamed) columns in the original order
                entry_text_str = ""
                # Get the list of renamed columns from the selected columns only
                selected_renamed_cols = [
                    app_instance.column_renames.get(col, col)
                    for col in app_instance.selected_columns
                ]
                for col in selected_renamed_cols:
                    if col in data_subset.columns:
                        entry_text_str += (
                            f"{col}: {format_value_for_prompt(first_entry[col])}\n"
                        )
                # Remove trailing newline
                if entry_text_str.endswith("\n"):
                    entry_text_str = entry_text_str[:-1]

                # Construct the prompt
                prompt = construct_prompt(
                    data_format_description=data_format_description,
                    entry_text=entry_text_str,
                    codebook=app_instance.codebook,
                    examples=app_instance.examples,
                    instructions="You are an assistant that evaluates data entries.",
                    selected_fields=app_instance.selected_fields,
                    output_format_example={
                        field: "Sample text" for field in app_instance.selected_fields
                    },
                )

                try:
                    response, usage = app_instance.llm_client.get_response(
                        prompt=prompt,
                        model=app_instance.selected_model,
                        app_instance=app_instance,
                        **_request_options(app_instance),
                    )
                    cost_for_one = openai_api_calculate_cost(
                        usage,
                        app_instance.selected_model,
                        provider=getattr(app_instance, "selected_provider", None),
                    )
                    total_cost_estimate = (
                        cost_for_one * num_rows * n_runs * n_completions
                    )

                    st.info(
                        f"Estimated cost for processing one entry: ${cost_for_one:.4f}"
                    )
                    st.info(
                        f"Estimated cost for {num_rows} entries × {n_runs} runs × {n_completions} completions: ${total_cost_estimate:.4f}"
                    )

                    st.session_state["cost_for_one"] = cost_for_one
                    st.session_state["total_cost_estimate"] = total_cost_estimate

                except Exception as e:
                    st.error(f"Error estimating cost: {e}")

            # ------------------------------------------------------------------
            # Debug mode (to show the constructed prompt for each row)
            # ------------------------------------------------------------------
            debug_key = "debug_mode_checkbox"
            debug_mode = st.checkbox(
                "Show constructed prompt for debugging",
                value=False,
                key=debug_key,
            )

            # ------------------------------------------------------------------
            # Run Analysis
            # ------------------------------------------------------------------
            button_text = "Run Analysis"
            button_key = "run_analysis_button"

            if st.button(button_text, key=button_key):
                st.info("Processing entries...")

                # Prepare data to process
                data_to_process = data_subset.head(num_rows)

                # Process the data using multiple runs if specified
                if n_runs > 1:
                    results_df, early_stop = _process_multiple_runs(
                        app_instance, data_to_process, n_runs, debug_mode
                    )
                else:
                    results_df, early_stop = _process_data_with_llm(
                        app_instance, data_to_process, debug_mode, run_number=1
                    )

                # For Step 6: Just store the results
                app_instance.results = results_df.to_dict("records")
                st.session_state["results"] = app_instance.results

                if not early_stop:
                    st.success("Analysis completed!")

                # ------------------------------------------------------------------
                # Store final DataFrame in session and mark analysis as completed
                # ------------------------------------------------------------------
                st.session_state["results_df"] = results_df
                st.session_state["analysis_completed"] = True
                st.session_state["n_runs_used"] = n_runs
                st.session_state["entries_processed"] = len(data_to_process)
                clear_evaluation_result_cache(
                    st.session_state, prefix=ANNOTATION_EVALUATION_PREFIX
                )

            # ------------------------------------------------------------------
            # Display results (outside button block to persist across reruns)
            # ------------------------------------------------------------------
            if st.session_state.get("analysis_completed", False):
                results_df = st.session_state["results_df"]
                n_runs_used = st.session_state.get("n_runs_used", 1)
                entries_processed = st.session_state.get("entries_processed", 0)

                # Display results with run information
                if n_runs_used > 1:
                    st.subheader("Multi-Run Analysis Results")

                    # Show summary statistics
                    st.write(f"**Total entries processed:** {entries_processed}")
                    st.write(f"**Number of runs:** {n_runs_used}")
                    st.write(f"**Total result rows:** {len(results_df)}")

                    # Option to view results by run or aggregated
                    view_option = st.radio(
                        "View results:",
                        ["Aggregated (all runs)", "By individual run"],
                        key="results_view_option",
                    )

                    if view_option == "By individual run":
                        available_runs = sorted(results_df["run"].unique())
                        _sync_choice_widget_state(
                            widget_key="selected_run_view",
                            valid_options=available_runs,
                            default_value=available_runs[0],
                        )
                        selected_run = st.selectbox(
                            "Select run to view:",
                            options=available_runs,
                            key="selected_run_view",
                        )
                        display_df = results_df[results_df["run"] == selected_run]
                        st.write(f"**Results for Run {selected_run}:**")
                    else:
                        display_df = results_df
                        st.write("**All Results (All Runs):**")

                    st.dataframe(display_df.head())
                else:
                    st.subheader("Analysis Results")
                    st.dataframe(results_df.head())

                # Provide a download button for results
                format_choice = st.radio(
                    "Choose the output format:",
                    ("Excel (.xlsx)", "CSV (.csv)"),
                    index=0,
                )

                filename_input = st.text_input(
                    "**Enter a filename for your results:**",
                    value=f"analysis_results_{datetime.now():%Y%m%d_%H%M%S_%f}",
                    key="results_filename_input",
                )

                if format_choice == "Excel (.xlsx)":
                    if not filename_input.endswith(".xlsx"):
                        filename_input += ".xlsx"

                    output = io.BytesIO()
                    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
                        results_df.to_excel(writer, index=False, sheet_name="Results")
                    data_file = output.getvalue()
                    mime_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

                else:  # CSV
                    if not filename_input.endswith(".csv"):
                        filename_input += ".csv"

                    data_file = results_df.to_csv(index=False).encode("utf-8")
                    mime_type = "text/csv"

                st.download_button(
                    label="💾 **Download Results as Excel**",
                    data=data_file,
                    file_name=filename_input,
                    mime=mime_type,
                    key="download_results_button",
                )

                return results_df

    return None
