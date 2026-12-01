"""High-recall clarity screening, with paired policies and auditable checkpoints.

Screening labels are intentionally different from definitive clarity labels:
ReviewFlag=1 means "send to a human", not "the question is definitely unclear".
This module does not change the existing annotation/scenario pipeline.
"""

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import binomtest


POLICIES = ("single", "majority_of_3", "any_of_3")
SCHEMA_VERSION = 1


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sha(value):
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _now():
    return datetime.now(ZoneInfo("Europe/Paris")).isoformat()


def prepare_clarity_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep all rows, including human-unclear items; permit unlabeled input.

    Headers are matched case-insensitively. ReferenceClarity is an explicit GT
    when present, otherwise a strict majority of a *complete* human panel.
    Missing references remain missing and are not used in labelled metrics.
    """
    lookup = {str(column).casefold(): column for column in frame}
    if len(lookup) != len(frame.columns):
        raise ValueError("Duplicate column names after case normalization.")
    required = ["id", "question", "text"]
    if any(name not in lookup for name in required):
        raise ValueError("The dataset must contain Id, Question, and Text columns.")
    result = pd.DataFrame(index=frame.index)
    for name in required:
        result[name.title()] = frame[lookup[name]].astype("string").str.strip()
    if (
        result["Id"].isna().any()
        or result["Id"].eq("").any()
        or result["Id"].duplicated().any()
    ):
        raise ValueError("Every item needs a unique, nonempty Id.")
    result[["Question", "Text"]] = result[["Question", "Text"]].fillna("")
    human_columns = [
        column
        for column in frame
        if str(column).casefold().startswith("rater_")
        and str(column).casefold().endswith("_clarity")
    ]
    gt_column = lookup.get("gt_clarity")
    references = human_columns + ([gt_column] if gt_column is not None else [])
    ratings = pd.DataFrame(index=frame.index)
    for column in references:
        raw = frame[column].replace("", pd.NA)
        numeric = pd.to_numeric(raw, errors="coerce")
        if (raw.notna() & numeric.isna()).any() or not numeric.dropna().isin(
            [0, 1]
        ).all():
            raise ValueError(
                f"Invalid clarity reference in {column!r}; expected 0, 1, or missing."
            )
        ratings[column] = numeric.astype("Int64")
        result[column] = ratings[column]
    if gt_column is not None:
        reference = ratings[gt_column]
    elif human_columns:
        panel = ratings[human_columns]
        complete = panel.notna().all(axis=1)
        n_zero = panel.eq(0).sum(axis=1)
        n_one = panel.eq(1).sum(axis=1)
        reference = pd.Series(pd.NA, index=frame.index, dtype="Int64")
        reference.loc[complete & (n_zero > len(human_columns) / 2)] = 0
        reference.loc[complete & (n_one > len(human_columns) / 2)] = 1
    else:
        reference = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    result["ReferenceClarity"] = reference.astype("Int64")
    result["ReferenceUnclear"] = 1 - result["ReferenceClarity"]
    result["HumanClarityLabels"] = (
        [
            _json([None if pd.isna(value) else int(value) for value in row])
            for row in ratings.reindex(columns=human_columns).itertuples(
                index=False, name=None
            )
        ]
        if human_columns
        else ["[]"] * len(result)
    )
    if result.empty:
        raise ValueError("The screening dataset is empty.")
    return result.reset_index(drop=True)


def build_screening_prompt(codebook: str, item: Mapping[str, Any]) -> str:
    """Send only the source text and child question; never human labels or IDs."""
    payload = {
        "source_text": str(item["Text"]),
        "child_question": str(item["Question"]),
    }
    return codebook.rstrip() + "\n\nDonnées à examiner (JSON) :\n" + _json(payload)


def parse_screening_response(raw: str) -> Dict[str, Any]:
    """Require explicit JSON fields; never infer a flag from incidental digits."""
    if not isinstance(raw, str):
        raise ValueError("The response is not text.")
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("The response must be one JSON object.")
    flag = parsed.get("ReviewFlag")
    if type(flag) is not int or flag not in [0, 1]:
        raise ValueError("ReviewFlag must be the integer 0 or 1.")
    reasoning = parsed.get("Reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise ValueError("A nonempty Reasoning field is required.")
    if "InterpretedQuestion" not in parsed:
        raise ValueError("InterpretedQuestion is required (text or null).")
    interpreted = parsed["InterpretedQuestion"]
    if interpreted is not None and (
        not isinstance(interpreted, str) or not interpreted.strip()
    ):
        raise ValueError("InterpretedQuestion must be nonempty text or null.")
    if flag == 0 and interpreted is None:
        raise ValueError("An unflagged question requires an explicit interpretation.")
    return {
        "flag": flag,
        "reasoning": reasoning.strip(),
        "interpreted_question": interpreted,
    }


def _manifest(data, codebooks, scenarios):
    records = json.loads(data.to_json(orient="records", force_ascii=False))
    if not scenarios:
        raise ValueError("Configure at least one scenario.")
    names = set()
    normalized = []
    for original in scenarios:
        scenario = dict(original)
        for field in [
            "scenario_name",
            "codebook_name",
            "provider",
            "model",
            "temperature",
            "n_runs",
            "n_completions",
        ]:
            if field not in scenario:
                raise ValueError(f"Scenario is missing {field!r}.")
        name = scenario["scenario_name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each scenario_name must be nonempty and unique.")
        names.add(name)
        if scenario["codebook_name"] not in codebooks:
            raise ValueError(f"Unknown codebook: {scenario['codebook_name']!r}")
        if (
            not isinstance(codebooks[scenario["codebook_name"]], str)
            or not codebooks[scenario["codebook_name"]].strip()
        ):
            raise ValueError("A codebook must be nonempty text.")
        if type(scenario["n_runs"]) is not int or scenario["n_runs"] < 1:
            raise ValueError("n_runs must be a positive integer.")
        if type(scenario["n_completions"]) is not int or scenario["n_completions"] != 3:
            raise ValueError("This paired comparison requires n_completions=3.")
        if not isinstance(scenario["temperature"], (int, float)) or not math.isfinite(
            scenario["temperature"]
        ):
            raise ValueError("temperature must be finite.")
        scenario["max_tokens"] = scenario.get("max_tokens", 4096)
        if type(scenario["max_tokens"]) is not int or scenario["max_tokens"] < 1:
            raise ValueError("max_tokens must be a positive integer.")
        if set(scenario) - {
            "scenario_name",
            "codebook_name",
            "provider",
            "model",
            "temperature",
            "n_runs",
            "n_completions",
            "max_tokens",
        }:
            raise ValueError(
                "Unexpected scenario parameters; keep credentials outside SCENARIOS."
            )
        normalized.append(scenario)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "data": records,
        "codebooks": dict(codebooks),
        "scenarios": normalized,
    }
    return {**manifest, "fingerprint": _sha(manifest)}


def _record_key(record):
    return (
        record["scenario_name"],
        str(record["Id"]),
        int(record["run"]),
        int(record["completion"]),
    )


def _read_records(path):
    if not path.exists():
        return []
    records, seen = [], set()
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            key = _record_key(record)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Invalid checkpoint line {number}; inspect {path} before resuming."
            ) from exc
        if key in seen:
            raise ValueError(f"Duplicate completion in checkpoint: {key!r}")
        seen.add(key)
        records.append(record)
    return records


def load_screening_run(run_dir):
    """Read a self-contained snapshot without constructing an API client."""
    directory = Path(run_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported screening export version.")
    core = {
        key: manifest[key]
        for key in ["schema_version", "data", "codebooks", "scenarios"]
    }
    if _sha(core) != manifest.get("fingerprint"):
        raise ValueError("The saved manifest fingerprint is invalid.")
    raw = pd.DataFrame(_read_records(directory / "completions.jsonl"))
    data = pd.DataFrame(manifest["data"])
    data["ReferenceClarity"] = pd.to_numeric(
        data["ReferenceClarity"], errors="coerce"
    ).astype("Int64")
    data["ReferenceUnclear"] = pd.to_numeric(
        data["ReferenceUnclear"], errors="coerce"
    ).astype("Int64")
    return data, raw, manifest


def _default_client(scenario):
    # Imported only inside an explicitly enabled paid run.
    import os
    from qualitative_analysis.config import MODEL_CONFIG
    from qualitative_analysis.model_interaction import get_llm_client

    provider = scenario["provider"]
    if provider not in MODEL_CONFIG:
        raise ValueError(f"Unknown provider: {provider!r}")
    settings = dict(MODEL_CONFIG[provider])
    environment_key = {
        "openrouter": "OPENROUTER_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "azure": "AZURE_API_KEY",
        "together": "TOGETHER_API_KEY",
    }.get(provider)
    if environment_key:
        settings["api_key"] = os.getenv(environment_key) or settings.get("api_key")
        if not settings.get("api_key"):
            raise ValueError(
                f"Set {environment_key} in .env or Colab secrets before running."
            )
    return get_llm_client(provider, settings, model=scenario["model"])


def _default_cost(usage, scenario):
    from qualitative_analysis.cost_estimation import openai_api_calculate_cost

    return openai_api_calculate_cost(
        usage, scenario["model"], provider=scenario["provider"]
    )


def run_screening_experiment(
    data,
    codebooks,
    scenarios,
    run_dir,
    *,
    resume=False,
    max_new_calls=500,
    max_consecutive_errors=3,
    verbose=False,
    client_factory=None,
    cost_estimator=None,
):
    """Request three responses per item/run; persist *every* attempt immediately.

    Resume skips already recorded attempts, including errors. It refuses changed
    data, prompts, or model settings, and checks the call cap before any calls.
    Errors are never silently retried; they cause manual review downstream.
    Factories can be injected for fully offline tests.
    """
    if type(max_consecutive_errors) is not int or max_consecutive_errors < 1:
        raise ValueError("max_consecutive_errors must be a positive integer.")
    manifest = _manifest(data, codebooks, scenarios)
    directory = Path(run_dir)
    if directory.exists():
        if not resume:
            raise ValueError(
                "Run directory already exists; use resume=True or a new directory."
            )
        _, raw, old = load_screening_run(directory)
        if old["fingerprint"] != manifest["fingerprint"]:
            raise ValueError(
                "Cannot resume: data, prompts, or scenario settings have changed."
            )
        records = raw.to_dict("records")
    else:
        if resume:
            raise FileNotFoundError("The requested resume directory does not exist.")
        records = []
    completed = {_record_key(row) for row in records}
    planned = [
        (scenario, item, run, completion)
        for scenario in manifest["scenarios"]
        for run in range(1, scenario["n_runs"] + 1)
        for item in manifest["data"]
        for completion in range(1, 4)
    ]
    valid_keys = {
        (s["scenario_name"], str(item["Id"]), run, completion)
        for s, item, run, completion in planned
    }
    if completed - valid_keys:
        raise ValueError("The checkpoint contains completions outside its manifest.")
    pending = [
        entry
        for entry in planned
        if (entry[0]["scenario_name"], str(entry[1]["Id"]), entry[2], entry[3])
        not in completed
    ]
    if (
        type(max_new_calls) is not int
        or max_new_calls < 0
        or len(pending) > max_new_calls
    ):
        raise ValueError(
            f"This run needs {len(pending)} new calls; review max_new_calls before enabling it."
        )
    if not directory.exists():
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "manifest.json").write_text(
            _json({**manifest, "created_at": _now()}), encoding="utf-8"
        )
    clients = {}
    make_client = client_factory or _default_client
    estimate_cost = cost_estimator or _default_cost
    consecutive_errors = 0
    for scenario, item, run, completion in pending:
        name = scenario["scenario_name"]
        record = {
            "scenario_name": name,
            "codebook_name": scenario["codebook_name"],
            "provider": scenario["provider"],
            "model": scenario["model"],
            "run": run,
            "completion": completion,
            "Id": str(item["Id"]),
            "timestamp": _now(),
            "status": "pending",
            "flag": None,
            "reasoning": None,
            "interpreted_question": None,
            "raw_response": None,
            "error": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "estimated_cost_usd": None,
            "cost_error": None,
        }
        fatal_status = None
        if not item["Question"].strip():
            record.update(
                status="input_error",
                error="Missing child question; manual review required.",
            )
        else:
            # Credential/configuration errors are raised, not converted into
            # hundreds of artificial model failures.
            if name not in clients:
                clients[name] = make_client(scenario)
            prompt = build_screening_prompt(codebooks[scenario["codebook_name"]], item)
            record["prompt_sha256"] = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            try:
                response, usage = clients[name].get_response(
                    prompt=prompt,
                    model=scenario["model"],
                    temperature=scenario["temperature"],
                    max_tokens=scenario["max_tokens"],
                    verbose=verbose,
                )
                record["raw_response"] = response
                if usage is not None:
                    for field in ["prompt_tokens", "completion_tokens", "total_tokens"]:
                        value = getattr(usage, field, None)
                        record[field] = int(value) if value is not None else None
                    try:
                        record["estimated_cost_usd"] = float(
                            estimate_cost(usage, scenario)
                        )
                    except Exception as exc:
                        record["cost_error"] = f"{type(exc).__name__}: {exc}"
                try:
                    record.update(parse_screening_response(response), status="ok")
                except (ValueError, TypeError) as exc:
                    record.update(
                        status="parse_error", error=f"{type(exc).__name__}: {exc}"
                    )
            except Exception as exc:
                record.update(status="api_error", error=f"{type(exc).__name__}: {exc}")
                status_code = getattr(exc, "status_code", None)
                if status_code in {400, 401, 402, 403, 404, 422, 429}:
                    fatal_status = status_code
        with (directory / "completions.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(_json(record) + "\n")
            handle.flush()
        records.append(record)
        if verbose:
            print(
                f"{name}: run {run}, item {item['Id']}, completion {completion}: {record['status']}"
            )
        consecutive_errors = (
            consecutive_errors + 1
            if record["status"] in {"api_error", "parse_error"}
            else 0
        )
        if fatal_status is not None or consecutive_errors >= max_consecutive_errors:
            raise RuntimeError(
                f"Stopped after an API/configuration error or {consecutive_errors} consecutive failures. "
                f"All completed attempts are saved in {directory}. Inspect them before resuming."
            )
    return pd.DataFrame(records), manifest


def derive_screening_policies(data, raw, manifest):
    """Apply all three policies to the same responses; missing output flags review.

    A technical failure in a policy's required responses forces review even if
    other responses say clear. ModelFlag remains separate from ReviewFlag so
    technical failures cannot masquerade as successful model detections.
    """
    records = raw.to_dict("records") if not raw.empty else []
    index = {}
    for record in records:
        key = _record_key(record)
        if key in index:
            raise ValueError("Duplicate completion in active results.")
        index[key] = record
    rows = []
    for scenario in manifest["scenarios"]:
        for run in range(1, scenario["n_runs"] + 1):
            for item in data.to_dict("records"):
                completions = [
                    index.get(
                        (scenario["scenario_name"], str(item["Id"]), run, number), {}
                    )
                    for number in range(1, 4)
                ]
                flags = [
                    (
                        r.get("flag")
                        if r.get("status") == "ok" and r.get("flag") in [0, 1]
                        else None
                    )
                    for r in completions
                ]
                detail = {}
                for number, record in enumerate(completions, start=1):
                    for field in [
                        "flag",
                        "reasoning",
                        "interpreted_question",
                        "raw_response",
                        "error",
                        "status",
                    ]:
                        detail[f"completion_{number}_{field}"] = record.get(field)
                for policy in POLICIES:
                    used = flags[:1] if policy == "single" else flags
                    technical = any(value is None for value in used)
                    if policy == "single":
                        model_flag = used[0]
                    elif policy == "majority_of_3":
                        model_flag = (
                            1
                            if used.count(1) >= 2
                            else (0 if used.count(0) >= 2 else None)
                        )
                    else:
                        model_flag = 1 if 1 in used else (0 if not technical else None)
                    rows.append(
                        {
                            **item,
                            **detail,
                            "scenario_name": scenario["scenario_name"],
                            "codebook_name": scenario["codebook_name"],
                            "provider": scenario["provider"],
                            "model": scenario["model"],
                            "run": run,
                            "policy": policy,
                            "ModelFlag": model_flag,
                            "ReviewFlag": int(technical or model_flag == 1),
                            "TechnicalReview": technical,
                            "valid_completions": sum(
                                value is not None for value in used
                            ),
                            "required_completions": len(used),
                            "completion_flags": _json(flags),
                        }
                    )
    return pd.DataFrame(rows)


def compute_screening_metrics(policies, confidence_level=0.95):
    """End-to-end screening metrics per run and mean/std over runs (not pooled).

    Positive = human-unclear / flagged. Technical-review fallbacks contribute
    to operational recall/workload, but their count and model-valid coverage
    are explicit. Exact recall CIs are per run only, never pooled over repeats.
    """
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie strictly between 0 and 1.")
    if policies.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = []
    for (scenario, policy, run), group in policies.groupby(
        ["scenario_name", "policy", "run"], sort=False
    ):
        truth = pd.to_numeric(group["ReferenceUnclear"], errors="coerce")
        labelled = truth.notna()
        flag = group["ReviewFlag"].astype(int)
        tp = int((labelled & truth.eq(1) & flag.eq(1)).sum())
        fn = int((labelled & truth.eq(1) & flag.eq(0)).sum())
        fp = int((labelled & truth.eq(0) & flag.eq(1)).sum())
        tn = int((labelled & truth.eq(0) & flag.eq(0)).sum())
        recall = tp / (tp + fn) if tp + fn else np.nan
        ci = (
            binomtest(tp, tp + fn).proportion_ci(
                confidence_level=confidence_level, method="exact"
            )
            if tp + fn
            else None
        )
        rows.append(
            {
                "scenario_name": scenario,
                "policy": policy,
                "run": int(run),
                "n_items": len(group),
                "n_labelled": int(labelled.sum()),
                "n_unclear": tp + fn,
                "n_clear": fp + tn,
                "caught_unclear": tp,
                "missed_unclear": fn,
                "flagged_clear": fp,
                "passed_clear": tn,
                "review_count": int(flag.sum()),
                "review_rate": float(flag.mean()),
                "unclear_recall": recall,
                "flag_precision": tp / (tp + fp) if tp + fp else np.nan,
                "clear_specificity": tn / (tn + fp) if tn + fp else np.nan,
                "technical_review_count": int(group["TechnicalReview"].sum()),
                "valid_policy_coverage": float((~group["TechnicalReview"]).mean()),
                "unclear_recall_ci_low": ci.low if ci else np.nan,
                "unclear_recall_ci_high": ci.high if ci else np.nan,
            }
        )
    per_run = pd.DataFrame(rows)
    summary = []
    fields = [
        c
        for c in per_run
        if c
        not in {
            "scenario_name",
            "policy",
            "run",
            "unclear_recall_ci_low",
            "unclear_recall_ci_high",
        }
    ]
    for (scenario, policy), group in per_run.groupby(
        ["scenario_name", "policy"], sort=False
    ):
        row = {
            "scenario_name": scenario,
            "policy": policy,
            "n_runs": int(group["run"].nunique()),
        }
        for field in fields:
            row[field] = group[field].mean()
            row[f"{field}_std"] = group[field].std(ddof=0)
        summary.append(row)
    return per_run, pd.DataFrame(summary)


def load_historical_clarity(data, path):
    """Find the previously missed unclear items without sending them to the LLM."""
    frame = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    frame = frame.loc[frame["split"].eq("train")].copy()
    frame["Id"] = (
        frame["verbatim"]
        .str.extract(r"(?m)^Id:\s*([^\r\n]+)", expand=False)
        .str.strip()
    )
    if frame["Id"].isna().any():
        raise ValueError("Cannot match historical rows to item IDs.")
    frame = frame.loc[frame["Id"].isin(data["Id"])].copy()
    frame["HistoricalClarity"] = pd.to_numeric(
        frame["Clarity_Classification"], errors="coerce"
    )
    frame = frame.merge(
        data[["Id", "Question", "ReferenceClarity"]],
        on="Id",
        how="left",
        validate="many_to_one",
    )
    missed = frame.loc[
        frame["ReferenceClarity"].eq(0) & frame["HistoricalClarity"].eq(1)
    ]
    return frame, missed[["Id", "Question"]].drop_duplicates().reset_index(drop=True)
