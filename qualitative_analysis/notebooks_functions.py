"""
notebooks_functions.py

This module provides general-purpose utility functions for processing text data (verbatims) 
using large language models (LLMs). It supports flexible classification workflows with both 
traditional prefix-based parsing and JSON-structured responses, along with token usage cost tracking.

Dependencies:
    - pandas
    - collections (Counter for majority voting)
    - typing (for type hints)
    - qualitative_analysis.parsing (for extracting classification codes and parsing JSON responses)
    - qualitative_analysis.cost_estimation (for calculating API costs)

Functions:
    - process_general_verbatims(verbatims_subset, llm_client, model_name, prompt_template, ...):
      Processes a list of verbatims by querying an LLM for each one. Supports both classic 
      prefix-based code extraction and JSON-structured response parsing. Includes majority 
      voting across multiple completions and comprehensive cost tracking.

    - majority_vote(labels):
      Returns the most common label from a list of labels, used for consensus across 
      multiple LLM completions.
"""

import json

from qualitative_analysis.parsing import (
    extract_code_from_response,
    parse_llm_response,
)
from qualitative_analysis.cost_estimation import openai_api_calculate_cost
import pandas as pd
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional


def process_general_verbatims(
    verbatims_subset: List[str],
    llm_client,
    model_name: str,
    prompt_template: str,
    label_field: Optional[str] = None,
    temperature: float = 0.0,
    json_output: bool = False,
    selected_fields: Optional[List[str]] = None,
    valid_labels: Optional[List[Any]] = None,
    n_completions: int = 1,
    majority_vote_fields: Optional[List[str]] = None,
    field_valid_labels: Optional[Dict[str, List[Any]]] = None,
    reasoning_fields_by_vote_field: Optional[Dict[str, str]] = None,
    null_fields_when_primary: Optional[Dict[Any, List[str]]] = None,
    verbose: bool = False,
    provider: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]], Dict[str, float]]:
    """
    Processes a list of verbatims by querying a language model for each verbatim,
    then extracts either a code (default) or specific JSON fields from the response.

    This function can operate in two modes:
      1) **Classic/Prefix Mode** (if `json_output=False`):
         Uses `extract_code_from_response` to parse out a single "Label" from the LLM response
         based on a specified `prefix`.
      2) **JSON Mode** (if `json_output=True`):
         Expects the LLM response to be valid JSON; then uses `parse_llm_response`
         to extract the fields listed in `selected_fields`.
         The "Label" is taken from ``label_field`` or from ``Classification``
         when no field is configured.

    Parameters
    ----------
    verbatims_subset : List[str]
        A list of verbatim (text) entries to process.

    llm_client : object
        An LLM client (or wrapper) that implements a `.get_response(...)` method
        to communicate with the model.

    model_name : str
        Name (or identifier) of the language model to use for classification/inference.

    prompt_template : str
        A string template used to build the final prompt for each verbatim.
        Must contain `"{verbatim_text}"` as a placeholder. Example:
          "You are an assistant...\n\nInput:\n{verbatim_text}\n\nRespond with 0 or 1."

    label_field : Optional[str], default=None
        The field name to use as the source for the "ModelPrediction" column.
        If `json_output=True`, this is the field name in the JSON response.
        If `json_output=False`, this is the prefix used by `extract_code_from_response`
        to locate the classification code within the LLM response.

    temperature : float, default=0.0
        Model generation temperature. Higher values produce more creative outputs.

    json_output : bool, default=False
        If True, the function expects valid JSON in the LLM response.
        Parsing is done via `parse_llm_response`, and you must provide `selected_fields`.

    selected_fields : Optional[List[str]], default=None
        The keys to extract from the LLM's JSON response. If `json_output=True` but
        no `selected_fields` is provided, the function raises a ValueError.
        Typically includes ["Validity", "Reasoning"], etc.

    valid_labels : Optional[List[Any]], default=None
        Allowed classification labels. Each completion is normalized and
        validated before it can participate in majority voting.

    n_completions : int, default=1
        Number of completions to request from the LLM for each verbatim.
        The final label is determined by majority vote among these completions.
        Failed requests do not discard other completions. If requests fail,
        a label requires more than half of the requested completions to agree;
        otherwise it remains missing. Completion errors are retained in the
        returned table.

    majority_vote_fields : list of str, optional
        Additional JSON fields to consolidate independently across completions.
        Fields not listed here are copied from a completion supporting the
        winning primary label.

    field_valid_labels : dict, optional
        Allowed labels for fields in ``majority_vote_fields``. Invalid or
        missing values are treated as missing votes for that field.

    reasoning_fields_by_vote_field : dict, optional
        Mapping from each voted classification field to its reasoning field.
        The retained reasoning comes from the first completion supporting that
        field's winning classification.

    null_fields_when_primary : dict, optional
        Mapping from a winning primary label to fields that must be set to
        ``None``. This supports gated schemas such as Clarity = 0 making all
        secondary ratings not applicable.

    verbose : bool, default=False
        If True, prints intermediate debugging logs and partial results.

    provider : Optional[str], default=None
        Provider used for provider-specific cost lookup. This is particularly
        useful for distinguishing OpenRouter from other slash-based model IDs.

    Returns
    -------
    results_df : pd.DataFrame
        A DataFrame with columns:
          - "Verbatim": The original verbatim text.
          - "Label": The extracted code or JSON field (e.g. "Validity").

    verbatim_costs : List[Dict[str, Any]]
        A list of dictionaries, each containing:
          - "Verbatim": The original text.
          - "Tokens Used": The model's token usage for this call (if available).
          - "Cost": The estimated cost for this single inference call.

    totals : Dict[str, float]
        Aggregated totals across all verbatims:
          - "total_tokens_used": Sum of tokens used.
          - "total_cost": Accumulated cost for all requests.

    Raises
    ------
    ValueError
        If `json_output=True` but `selected_fields` is None or empty.
        (User must specify which fields to parse from JSON.)
    """

    results = []
    verbatim_costs = []
    total_tokens_used = 0
    total_cost = 0.0

    if (
        not isinstance(n_completions, int)
        or isinstance(n_completions, bool)
        or n_completions < 1
    ):
        raise ValueError("n_completions must be a positive integer.")

    # If user sets json_output=True but didn't provide fields => enforce at least one field.
    if json_output and (not selected_fields or len(selected_fields) == 0):
        raise ValueError(
            "You must provide at least one field name in `selected_fields` "
            "when `json_output=True`."
        )

    for idx, verbatim_text in enumerate(verbatims_subset, start=1):
        if verbose:
            print(f"\n=== Processing Verbatim {idx}/{len(verbatims_subset)} ===")

        # Build the final prompt for this verbatim
        final_prompt = prompt_template.format(verbatim_text=verbatim_text)

        # We'll store each completion's label for majority voting
        completion_labels = []
        completion_fields = []
        completion_errors = []

        # We'll track usage/cost for all completions for this verbatim
        tokens_used_for_this_verbatim = 0
        cost_for_this_verbatim = 0.0

        def request_completions():
            for completion_index in range(n_completions):
                try:
                    yield llm_client.get_response(
                        prompt=final_prompt,
                        model=model_name,
                        max_tokens=10000,
                        temperature=temperature,
                        verbose=verbose,
                    )
                except Exception as exc:
                    error = (
                        f"Completion {completion_index + 1}/{n_completions}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    completion_errors.append(error)
                    print(f"Request failed for verbatim {idx}: {error}")

        try:
            for response_text, usage in request_completions():
                # Usage is billed even if subsequent response parsing fails.
                if usage:
                    tokens_used_for_this_verbatim += usage.total_tokens
                    cost_for_this_verbatim += openai_api_calculate_cost(
                        usage, model_name, provider=provider
                    )

                # JSON mode
                if json_output:
                    # By default, notebook scenarios use "Classification".
                    key_for_label = (
                        label_field if label_field is not None else "Classification"
                    )

                    # Parse the JSON response to extract all fields
                    parsed_fields = parse_llm_response(
                        response_text,
                        selected_fields=None,  # Pass None to extract all fields
                        label_field=key_for_label,
                        valid_labels=valid_labels,
                    )

                    # Get the label for majority voting
                    label = parsed_fields.get(key_for_label, None)

                    # If JSON parsing failed for the primary label field, try
                    # prefix extraction.
                    if label is None and label_field is not None:
                        if verbose:
                            print(
                                f"JSON parsing failed for {key_for_label!r}; "
                                f"attempting prefix extraction with {label_field!r}"
                            )
                        label = extract_code_from_response(
                            response_text, prefix=label_field
                        )
                        if label is not None and verbose:
                            print(
                                f"Successfully extracted label '{label}' using prefix method"
                            )

                        # Ultimate fallback: If prefix extraction also failed, try to extract any number from the response
                        if label is None:
                            if verbose:
                                print(
                                    "Prefix extraction also failed, attempting to extract any number from response"
                                )
                            # Look for a standalone integer. It is validated
                            # against the configured label set below.
                            import re

                            numbers = re.findall(
                                r"(?<!\w)[+-]?\d+(?!\w)", response_text
                            )
                            if numbers:
                                # Take the last occurrence (often the final classification)
                                label = int(numbers[-1])
                                if verbose:
                                    print(
                                        f"Ultimate fallback extracted label '{label}' from numbers: {numbers}"
                                    )
                            else:
                                if verbose:
                                    print(
                                        "No standalone integer label found in response"
                                    )
                else:
                    # Classic prefix-based mode
                    # extract_code_from_response is a helper you have elsewhere
                    label = extract_code_from_response(
                        response_text, prefix=label_field
                    )
                    parsed_fields = None

                if valid_labels is not None:
                    value_text = str(label).strip()
                    canonical_label = None
                    for configured_label in valid_labels:
                        if (
                            label == configured_label
                            or value_text == str(configured_label).strip()
                        ):
                            canonical_label = configured_label
                            break
                        try:
                            if float(label) == float(configured_label):
                                canonical_label = configured_label
                                break
                        except (TypeError, ValueError):
                            pass

                    if canonical_label is None:
                        raise ValueError(
                            f"Model label {label!r} is outside the configured labels "
                            f"{valid_labels!r}."
                        )
                    label = canonical_label

                # Store the label for majority voting
                completion_labels.append(label)
                completion_fields.append(parsed_fields)

            # Apply majority-vote on the n_completions
            final_label = majority_vote(completion_labels)
            if final_label is None:
                raise ValueError(
                    "No valid completion was received. " + "; ".join(completion_errors)
                )
            if (
                completion_errors
                and completion_labels.count(final_label) <= n_completions // 2
            ):
                raise ValueError(
                    f"No majority of the {n_completions} requested completions "
                    f"survived the request failures (valid votes: {completion_labels!r}). "
                    + "; ".join(completion_errors)
                )

            # Keep auxiliary fields (for example, reasoning) from a completion
            # that supports the winning label. Previously the fields always came
            # from the final completion, even when it lost the majority vote.
            representative_fields = next(
                (
                    fields
                    for label, fields in zip(completion_labels, completion_fields)
                    if label == final_label and fields
                ),
                None,
            )

            voted_fields: Dict[str, Any] = {}
            if json_output and majority_vote_fields:
                configured_field_labels = field_valid_labels or {}
                for field in majority_vote_fields:
                    field_votes = []
                    for fields in completion_fields:
                        value = fields.get(field) if fields else None
                        allowed_values = configured_field_labels.get(field)
                        if allowed_values is not None:
                            value = _canonicalize_optional_label(value, allowed_values)
                        elif pd.isna(value):
                            value = None
                        field_votes.append(value)
                    winner = majority_vote(field_votes)
                    if (
                        completion_errors
                        and field_votes.count(winner) <= n_completions // 2
                    ):
                        winner = None
                    voted_fields[field] = winner

                # The primary field has already been validated and voted above.
                voted_fields[key_for_label] = final_label

                for vote_field, reasoning_field in (
                    reasoning_fields_by_vote_field or {}
                ).items():
                    winning_value = voted_fields.get(vote_field)
                    winning_reasoning = None
                    allowed_values = configured_field_labels.get(vote_field)
                    for fields in completion_fields:
                        if not fields:
                            continue
                        completion_value = fields.get(vote_field)
                        if allowed_values is not None:
                            completion_value = _canonicalize_optional_label(
                                completion_value, allowed_values
                            )
                        if completion_value != winning_value:
                            continue
                        candidate_reasoning = fields.get(reasoning_field)
                        if (
                            candidate_reasoning is not None
                            and str(candidate_reasoning).strip()
                        ):
                            winning_reasoning = candidate_reasoning
                            break
                    voted_fields[reasoning_field] = winning_reasoning

                for trigger_label, fields_to_null in (
                    null_fields_when_primary or {}
                ).items():
                    if final_label == trigger_label:
                        for field in fields_to_null:
                            voted_fields[field] = None

            # Record the results
            if json_output and representative_fields:
                # Include all parsed fields in the results
                result_row = {"Verbatim": verbatim_text, "Label": final_label}

                # Add all fields from the parsed JSON response
                for field, value in representative_fields.items():
                    result_row[field] = value

                result_row.update(voted_fields)

                results.append(result_row)
            else:
                # Just include the label for non-JSON output
                results.append({"Verbatim": verbatim_text, "Label": final_label})

            results[-1].update(
                {
                    "n_completions_requested": n_completions,
                    "n_completions_valid": len(completion_labels),
                    "completion_labels": json.dumps(completion_labels),
                    "completion_errors": json.dumps(completion_errors),
                }
            )

            # Add cost info for this verbatim
            verbatim_costs.append(
                {
                    "Verbatim": verbatim_text,
                    "Tokens Used": tokens_used_for_this_verbatim,
                    "Cost": cost_for_this_verbatim,
                }
            )

            # Update global totals
            total_tokens_used += tokens_used_for_this_verbatim
            total_cost += cost_for_this_verbatim

            if verbose:
                print(f"Labels from {n_completions} completions => {completion_labels}")
                print(f"Final (majority) label => {final_label}")
                print(f"Tokens used => {tokens_used_for_this_verbatim}")
                print(f"Cost => {cost_for_this_verbatim:.4f}")

        except Exception as e:
            # Handle any errors in retrieving/parsing
            print(f"Critical Error processing verbatim {idx}")
            print(f"Error Type: {type(e).__name__}")
            print(f"Error Message: {str(e)}")

            # Store error details so you don't lose track of which verbatim failed
            results.append(
                {
                    "Verbatim": verbatim_text,
                    "Label": None,
                    **{field: None for field in selected_fields or []},
                    "Error": str(e),
                    "n_completions_requested": n_completions,
                    "n_completions_valid": len(completion_labels),
                    "completion_labels": json.dumps(completion_labels),
                    "completion_errors": json.dumps(completion_errors),
                }
            )
            verbatim_costs.append(
                {
                    "Verbatim": verbatim_text,
                    "Tokens Used": tokens_used_for_this_verbatim,
                    "Cost": cost_for_this_verbatim,
                    "Error": str(e),
                }
            )
            total_tokens_used += tokens_used_for_this_verbatim
            total_cost += cost_for_this_verbatim

    # Summarize total usage
    totals = {"total_tokens_used": total_tokens_used, "total_cost": total_cost}

    # Create a DataFrame of all results
    results_df = pd.DataFrame(results)

    return results_df, verbatim_costs, totals


def majority_vote(labels: List[Any]) -> Optional[Any]:
    """
    Returns the most common label in the list.
    Breaks ties by returning the first label with the highest count.
    If the list is empty, returns None.
    """
    if not labels:
        return None
    counter = Counter(labels)
    # `most_common(1)` returns [(label, count)] for the top label
    return counter.most_common(1)[0][0]


def _canonicalize_optional_label(
    value: Any, allowed_values: List[Any]
) -> Optional[Any]:
    """Return a configured label equivalent to ``value``, or ``None``."""
    if value is None or pd.isna(value):
        return None

    value_text = str(value).strip()
    for allowed_value in allowed_values:
        if value == allowed_value or value_text == str(allowed_value).strip():
            return allowed_value
        try:
            if float(value) == float(allowed_value):
                return allowed_value
        except (TypeError, ValueError):
            pass
    return None
