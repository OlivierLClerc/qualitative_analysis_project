"""Streamlit adapter for the notebook's joint-call scenario runner.

No credentials enter scenario exports. Clients are injected with context-local
overrides; neither environment variables nor shared provider configuration change.
"""

from copy import copy
from datetime import datetime, timezone
import hashlib
import json

import pandas as pd
import streamlit as st

from streamlit_app.analysis import format_value_for_prompt
from qualitative_analysis.model_interaction import use_session_clients
from qualitative_analysis.scenario_runner import run_scenarios
from streamlit_app.data_upload import load_uploaded_dataset
from streamlit_app.evaluation_dashboard import render_evaluation_dashboard


def prepare_scenario_data(frame, input_columns, annotation_columns, renames=None):
    """Keep source identity and never include human ratings in the prompt."""
    renames = renames or {}
    if not input_columns:
        raise ValueError("Select at least one input column in Step 2.")
    if set(input_columns) & set(annotation_columns):
        raise ValueError("Human/GT annotation columns cannot also be prompt inputs.")
    missing = set(input_columns + annotation_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    if not frame.index.is_unique:
        raise ValueError("Dataset row indexes must be unique.")
    result = frame[annotation_columns].copy()
    result["verbatim"] = pd.Series(
        [
            "\n".join(
                f"{renames.get(column, column)}: {format_value_for_prompt(row[column])}"
                for column in input_columns
            )
            for _, row in frame.iterrows()
        ],
        index=frame.index,
        dtype=object,
    )
    return result


def build_scenario(settings, app, codebooks):
    if not isinstance(settings, dict):
        raise ValueError("Each scenario must be a JSON object.")
    name = str(settings.get("scenario_name", "")).strip()
    if not name:
        raise ValueError("Each scenario needs a nonempty scenario_name.")
    codebook = codebooks[settings.get("codebook_name", "current")]
    fields = list(app.selected_fields)
    mappings = app.evaluation_mappings
    vote_fields = list(dict.fromkeys(m["llm_field"] for m in mappings))
    primary = getattr(app, "primary_label_field", None) or (
        vote_fields[0] if vote_fields else None
    )
    if primary not in fields:
        raise ValueError(
            "Configure an evaluation mapping and a primary label field first."
        )
    vote_fields = [primary] + [f for f in vote_fields if f != primary]
    enums = getattr(app, "field_enums", {})
    for field in vote_fields:
        if not enums.get(field):
            raise ValueError(f"Configure allowed labels for {field!r} in Step 4.")
    for key in ("n_runs", "n_completions", "max_iterations"):
        value = settings.get(key, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer.")
    if int(settings.get("max_tokens", app.max_tokens)) < 1:
        raise ValueError("max_tokens must be positive.")
    provider = app.selected_provider
    if settings.get("provider", provider) != provider:
        raise ValueError(
            "Use the provider configured in Step 5 (OpenRouter supports models from multiple vendors)."
        )
    model = settings.get("model", app.selected_model)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Each scenario needs a model ID.")
    # Escape literal codebook/example braces before the backend formats verbatim.
    descriptions = "\n".join(
        f"{name}: {description}"
        for name, description in getattr(app, "column_descriptions", {}).items()
        if description
    )
    instructions = (
        (codebook + "\n\n" + (app.examples or "") + "\n\n" + descriptions)
        .replace("{", "{{")
        .replace("}", "}}")
    )
    schema = {field: enums.get(field, "concise reasoning") for field in fields}
    response = (
        (
            "Return only one JSON object with these exact fields. Arrays below list "
            "allowed labels: return ONE label, not the array. Use null only when the "
            "codebook makes a dimension inapplicable.\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        .replace("{", "{{")
        .replace("}", "}}")
    )
    scenario = {
        "prompt_name": name,
        "template": instructions + "\n\nEntry:\n{verbatim_text}",
        "response_template": response,
        "json_output": True,
        "selected_fields": fields,
        "prefix": primary,
        "majority_vote_fields": vote_fields,
        "field_valid_labels": {f: enums[f] for f in vote_fields},
        "null_fields_when_primary": {
            next(
                (
                    label
                    for label in enums[primary]
                    if str(label) == str(trigger)
                    or (
                        isinstance(label, (int, float))
                        and str(trigger) in {str(int(label)), str(float(label))}
                    )
                ),
                trigger,
            ): targets
            for trigger, targets in getattr(app, "null_fields_when_primary", {}).items()
        },
        "provider_llm1": provider,
        "model_name_llm1": model,
        "temperature_llm1": float(settings.get("temperature", app.temperature)),
        "provider_llm2": provider,
        "model_name_llm2": settings.get("refiner_model", model),
        "temperature_llm2": float(settings.get("refiner_temperature", 0.0)),
        "n_completions": settings.get("n_completions", 1),
        "max_iterations": settings.get("max_iterations", 1),
        "subsample_size": settings.get("subsample_size", -1),
        "use_validation_set": settings.get("use_validation_set", False),
        "validation_size": settings.get("validation_size", 10),
        "evaluate_external_validation": True,
        "random_state": settings.get("random_state", 42),
    }
    reasoning = {}
    for field in vote_fields:
        candidate = field.replace("Classification", "Reasoning").replace(
            "classification", "reasoning"
        )
        if candidate != field and candidate in fields:
            reasoning[field] = candidate
    scenario["reasoning_fields_by_vote_field"] = reasoning
    return scenario, enums[primary]


class RecordingClient:
    """Forward settings and retain raw calls, including failures, for download."""

    def __init__(self, app, max_tokens, calls):
        self.app, self.max_tokens, self.calls = app, max_tokens, calls

    def get_response(self, prompt, model=None, **kwargs):
        context = copy(self.app)
        requested_fields = kwargs.pop("selected_fields", None)
        if requested_fields:
            # A structured-output provider must not force annotation fields
            # on LLM2's prompt-revision response.
            context.selected_fields = requested_fields
            context.field_types = {field: "string" for field in requested_fields}
            context.field_enums = {}
        context.temperature = kwargs.get("temperature", self.app.temperature)
        context.max_tokens = self.max_tokens
        kwargs.update(max_tokens=self.max_tokens, app_instance=context)
        record = {
            "model": model,
            "prompt": prompt,
            "temperature": context.temperature,
            "max_tokens": self.max_tokens,
            "time_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            response, usage = self.app.llm_client.get_response(
                prompt=prompt, model=model, **kwargs
            )
            record["response"] = response
            record["usage"] = (
                usage
                if isinstance(usage, dict)
                else {
                    k: getattr(usage, k, None)
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                }
            )
            return response, usage
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            self.calls.append(record)


def execute_scenario(
    settings, scenario, labels, app, data, external, gt_columns, calls
):
    primary = scenario["prefix"]
    refinement_columns = next(
        m["human_columns"] for m in app.evaluation_mappings if m["llm_field"] == primary
    )
    client = RecordingClient(
        app, int(settings.get("max_tokens", app.max_tokens)), calls
    )
    with use_session_clients({app.selected_provider: client}):
        return run_scenarios(
            scenarios=[scenario],
            data=data,
            annotation_columns=app.annotation_columns,
            labels=labels,
            n_runs=settings.get("n_runs", 1),
            verbose=False,
            refinement_annotation_columns=refinement_columns,
            external_validation_data=external,
            external_validation_annotation_columns=gt_columns or None,
        )


def freeze_evaluated_scenario(scenario, results, iteration):
    """Use the evaluated template, never silently fall back to the original."""
    selected = results[
        (results.prompt_name == scenario["prompt_name"])
        & (results.iteration == iteration)
    ]
    templates = (
        selected.get("prompt_template", pd.Series(dtype=object)).dropna().unique()
    )
    if len(templates) != 1:
        raise ValueError("The selected iteration has no unique saved prompt template.")
    return {
        **scenario,
        "template": templates[0],
        "subsample_size": -1,
        "use_validation_set": False,
        "evaluate_external_validation": False,
        "max_iterations": 1,
        "prompt_name": f"{scenario['prompt_name']}_iteration_{iteration}_full_dataset",
    }


def render_scenario_workflow(app):
    st.markdown("### Step 6: Notebook scenarios")
    st.caption(
        "Joint calls and optional LLM2 prompt refinement use the notebook backend. Split-dimension and Clarity-screening experiments still use their dedicated notebooks."
    )
    st.caption(
        "Scenario inputs preserve the original dataset text (including accents and punctuation); the optional ASCII normalization in Step 2 applies only to Single configuration."
    )
    if app.data is None or not app.selected_fields or not app.llm_client:
        st.info("Complete Steps 1–5 first.")
        return
    codebooks = {"current": app.codebook}
    uploads = st.file_uploader(
        "Additional codebooks (.txt/.md)",
        type=["txt", "md"],
        accept_multiple_files=True,
        key="scenario_codebooks",
    )
    for upload in uploads:
        if upload.name in codebooks:
            st.error(f"Duplicate codebook name: {upload.name}")
            return
        codebooks[upload.name] = upload.getvalue().decode("utf-8-sig")
    st.caption("Codebook names: " + ", ".join(codebooks))
    external_upload = st.file_uploader(
        "Optional development/validation dataset with consensus GT",
        type=["csv", "xlsx"],
        key="scenario_external",
    )
    delimiter = st.text_input(
        "External CSV delimiter", value=";", key="scenario_external_delimiter"
    )
    external, gt_columns, gt_mappings = None, [], []
    try:
        if external_upload is not None:
            external_upload.seek(0)
            external_raw = load_uploaded_dataset(external_upload, delimiter)
            for mapping in app.evaluation_mappings:
                column = st.selectbox(
                    f"GT for {mapping['name']}",
                    [None, *external_raw.columns],
                    key=f"scenario_gt_{mapping['id']}",
                )
                if column:
                    gt_columns.append(column)
                    gt_mappings.append({**mapping, "human_columns": [column]})
            gt_columns = list(dict.fromkeys(gt_columns))
            if not gt_columns:
                st.info("Select at least one GT column.")
                return
            external = prepare_scenario_data(
                external_raw, app.selected_columns, gt_columns, app.column_renames
            )
        data = prepare_scenario_data(
            app.data, app.selected_columns, app.annotation_columns, app.column_renames
        )
    except (ValueError, KeyError) as exc:
        st.error(str(exc))
        return
    validation_only = st.checkbox(
        "Evaluate only the external GT set",
        disabled=external is None,
        key="scenario_external_only",
    )
    if validation_only and external is not None:
        data = data.iloc[0:0]
    default = [
        {
            "scenario_name": "baseline",
            "codebook_name": "current",
            "model": app.selected_model,
            "temperature": app.temperature,
            "n_runs": 3,
            "n_completions": 1,
            "max_iterations": 1,
        }
    ]
    config_text = st.text_area(
        "Scenarios (JSON list)",
        value=json.dumps(default, indent=2),
        height=250,
        key="scenario_settings_json",
    )
    st.caption(
        "Add one object per codebook/model configuration. Optional: max_tokens, refiner_model, refiner_temperature, max_iterations, subsample_size, use_validation_set, validation_size, random_state. Refinement uses the primary dimension; the external GT set never supplies error examples to LLM2."
    )
    try:
        settings_list = json.loads(config_text)
        if not isinstance(settings_list, list) or not settings_list:
            raise ValueError("Provide a nonempty list of scenarios.")
        built = [build_scenario(settings, app, codebooks) for settings in settings_list]
        names = [s[0]["prompt_name"] for s in built]
        if len(set(names)) != len(names):
            raise ValueError("Scenario names must be unique.")
        if validation_only and any(s[0]["max_iterations"] > 1 for s in built):
            raise ValueError(
                "GT-only evaluation cannot refine prompts without a development dataset."
            )
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Scenario configuration: {exc}")
        return
    fingerprint = hashlib.sha256(
        (
            config_text
            + data.to_json()
            + (external.to_json() if external is not None else "")
            + json.dumps([built, app.evaluation_mappings, gt_mappings], default=str)
        ).encode()
    ).hexdigest()
    checkpoint = st.file_uploader(
        "Optional saved scenario checkpoint (.json)",
        type=["json"],
        key="scenario_checkpoint_upload",
    )
    if checkpoint is not None and st.button(
        "Restore checkpoint", key="scenario_checkpoint_restore"
    ):
        try:
            saved = json.loads(checkpoint.getvalue())
            if saved.get("fingerprint") != fingerprint:
                raise ValueError(
                    "Checkpoint does not match the current data, mappings and scenarios."
                )
            tables = [pd.DataFrame(records) for records in saved["results"]]
            for table in tables:
                if not {"prompt_name", "run", "split", "iteration"}.issubset(
                    table.columns
                ):
                    raise ValueError("Checkpoint result schema is incomplete.")
            st.session_state["notebook_scenario_results"] = tables
            st.session_state["notebook_scenario_calls"] = saved.get("calls", [])
            st.session_state["notebook_scenario_fingerprint"] = fingerprint
            st.session_state["notebook_scenario_timestamp"] = datetime.now(
                timezone.utc
            ).strftime("%Y%m%d_%H%M%S_%f")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            st.error(f"Could not restore checkpoint: {exc}")
    st.info(
        f"{len(data)} panel rows; {len(external) if external is not None else 0} external GT rows. Scenarios run only when you press the button below."
    )
    start = st.button(
        "Run notebook scenarios (paid calls)", key="run_notebook_scenarios"
    )
    can_resume = st.session_state.get("notebook_scenario_fingerprint") == fingerprint
    resume = st.button(
        "Continue unfinished scenarios (paid calls)",
        disabled=not can_resume,
        key="resume_notebook_scenarios",
    )
    st.caption(
        "Checkpoints retain completed scenarios, not partially completed runs. Continuing skips completed scenarios but repeats any interrupted scenario from its beginning."
    )
    if start or resume:
        if start:
            st.session_state["notebook_scenario_results"] = []
            st.session_state["notebook_scenario_calls"] = []
        st.session_state["notebook_scenario_fingerprint"] = fingerprint
        st.session_state["notebook_scenario_timestamp"] = datetime.now(
            timezone.utc
        ).strftime("%Y%m%d_%H%M%S_%f")
        calls = st.session_state["notebook_scenario_calls"]
        completed = {
            str(table.prompt_name.iloc[0])
            for table in st.session_state["notebook_scenario_results"]
            if not table.empty
        }
        for settings, (scenario, labels) in zip(settings_list, built):
            if scenario["prompt_name"] in completed:
                continue
            st.write(f"Running {scenario['prompt_name']}…")
            try:
                result = execute_scenario(
                    settings, scenario, labels, app, data, external, gt_columns, calls
                )
                st.session_state["notebook_scenario_results"].append(result)
            except Exception as exc:
                st.error(
                    f"Stopped at {scenario['prompt_name']}: {exc}. Completed scenarios and raw calls remain downloadable."
                )
                break
    results = st.session_state.get("notebook_scenario_results", [])
    if st.session_state.get("notebook_scenario_fingerprint") != fingerprint:
        if results:
            st.warning(
                "Configuration/data changed. Previous results are not evaluated against the new settings; rerun to refresh."
            )
        return
    timestamp = st.session_state.get("notebook_scenario_timestamp", "")
    calls = st.session_state.get("notebook_scenario_calls", [])
    st.download_button(
        "Download resumable checkpoint",
        json.dumps(
            {
                "fingerprint": fingerprint,
                "results": [table.to_dict("records") for table in results],
                "calls": calls,
            },
            ensure_ascii=False,
            default=str,
        ),
        file_name=f"scenario_checkpoint_{timestamp}.json",
        key="scenario_checkpoint_download",
    )
    st.download_button(
        "Download raw calls and configuration",
        json.dumps(
            {"scenarios": settings_list, "codebooks": codebooks, "calls": calls},
            ensure_ascii=False,
            default=str,
            indent=2,
        ),
        file_name=f"scenario_calls_{timestamp}.json",
        key="scenario_calls_download",
    )
    if not results:
        return
    frame = pd.concat(results, ignore_index=True)
    st.download_button(
        "Download scenario results",
        frame.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"scenario_results_{timestamp}.csv",
        key="scenario_results_download",
    )
    scenario_name = st.selectbox(
        "Scenario to evaluate", frame.prompt_name.unique(), key="scenario_metric_name"
    )
    subset = frame[frame.prompt_name == scenario_name]
    iteration = st.selectbox(
        "Prompt iteration",
        sorted(subset.iteration.unique()),
        key="scenario_metric_iteration",
    )
    subset = subset[subset.iteration == iteration]
    split = st.selectbox(
        "Dataset",
        subset.split.unique(),
        format_func=lambda s: (
            "External GT" if s == "val" and external is not None else s
        ),
        key="scenario_metric_split",
    )
    subset = subset[subset.split == split].copy()
    st.dataframe(subset)
    mappings = (
        gt_mappings
        if split == "val" and external is not None
        else app.evaluation_mappings
    )
    subset = subset.drop(columns=["ModelPrediction"], errors="ignore")
    subset["split"] = "train"  # Dashboard evaluates one already-selected reference set.
    key = (
        f"scenario_{timestamp}_{fingerprint[:12]}_{scenario_name}_{iteration}_{split}_"
    )
    mappings = [
        {**m, "allowed_labels": app.field_enums.get(m["llm_field"], [])}
        for m in mappings
    ]
    render_evaluation_dashboard(
        results_df=subset,
        evaluation_mappings=mappings,
        ui_key_prefix=key,
        use_mapping_kappa_weights=True,
        use_mapping_kripp_level_of_measurement=True,
        enable_classical_krippendorff=True,
    )
    st.markdown("### Step 8: Annotate a full dataset with the selected prompt")
    st.caption(
        "Choose the scenario and prompt iteration above after inspecting metrics. This step freezes that exact prompt and runs once, retaining its configured number of completions. It annotates every uploaded row; it does not refine the prompt or compute metrics."
    )
    full_upload = st.file_uploader(
        "Full dataset (same input columns; human labels optional)",
        type=["csv", "xlsx"],
        key="scenario_full_dataset",
    )
    if full_upload is not None:
        full_delimiter = st.text_input(
            "Full-dataset CSV delimiter", value=";", key="scenario_full_delimiter"
        )
        if st.button("Annotate full dataset (paid calls)", key="scenario_full_run"):
            try:
                full_upload.seek(0)
                full_raw = load_uploaded_dataset(full_upload, full_delimiter)
                full_data = prepare_scenario_data(
                    full_raw, app.selected_columns, [], app.column_renames
                )
                position = names.index(scenario_name)
                scenario, labels = built[position]
                frozen = freeze_evaluated_scenario(scenario, frame, iteration)
                full_app = copy(app)
                full_app.annotation_columns = []
                full_calls = []
                st.session_state["scenario_full_calls"] = full_calls
                full_results = execute_scenario(
                    {**settings_list[position], "n_runs": 1},
                    frozen,
                    labels,
                    full_app,
                    full_data,
                    None,
                    [],
                    full_calls,
                )
                # Keep all original columns for later joins and human review.
                full_results = full_results.merge(
                    full_raw,
                    left_on="sample_id",
                    right_index=True,
                    how="left",
                    suffixes=("", "_source"),
                    validate="one_to_one",
                )
                st.session_state["scenario_full_results"] = full_results
                st.session_state["scenario_full_timestamp"] = datetime.now(
                    timezone.utc
                ).strftime("%Y%m%d_%H%M%S_%f")
            except Exception as exc:
                st.error(f"Full-dataset annotation stopped: {exc}")
    if "scenario_full_results" in st.session_state:
        full_results = st.session_state["scenario_full_results"]
        stamp = st.session_state["scenario_full_timestamp"]
        st.download_button(
            "Download full annotations",
            full_results.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"full_annotations_{stamp}.csv",
            key="scenario_full_download",
        )
    if st.session_state.get("scenario_full_calls"):
        st.download_button(
            "Download full-dataset raw calls",
            json.dumps(
                st.session_state["scenario_full_calls"], ensure_ascii=False, default=str
            ),
            file_name="full_dataset_raw_calls.json",
            key="scenario_full_calls_download",
        )
