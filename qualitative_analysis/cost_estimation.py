"""
cost_estimation.py

This module estimates hosted-model API cost from token consumption. Direct
provider rates use the local pricing registry, while OpenRouter rates are read
from its public model catalog when available.

Dependencies:
    - qualitative_analysis.config
    - typing.Protocol

Classes:
    - UsageProtocol: Protocol to define the structure of the 'usage' object.

Functions:
    - get_model_pricing(model: str, provider: Optional[str] = None):
        Resolves direct-provider or live OpenRouter token rates.
    - openai_api_calculate_cost(usage: UsageProtocol, model: str = "gpt-4o") -> float:
        Calculates the total API usage cost in USD based on prompt and completion tokens.
"""

import json
from functools import lru_cache
from typing import Dict, Optional, Protocol
from urllib.request import Request, urlopen
import warnings

from qualitative_analysis.config import MODEL_PRICES


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
_WARNED_UNKNOWN_MODELS: set[str] = set()


class UsageProtocol(Protocol):
    """
    Protocol to define the structure of the 'usage' object.
    The object must have integer attributes for token usage details.
    """

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@lru_cache(maxsize=1)
def _get_openrouter_prices() -> Dict[str, Dict[str, float]]:
    """Return OpenRouter rates in USD per million tokens.

    OpenRouter publishes prices as USD per token. A failed request is converted
    to an empty cached result so an offline run does not retry the network for
    every completion.
    """
    request = Request(
        OPENROUTER_MODELS_URL,
        headers={"User-Agent": "LLM4Humanities-cost-estimator/1.0"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            payload = json.load(response)
    except (OSError, ValueError):
        return {}

    prices: Dict[str, Dict[str, float]] = {}
    if not isinstance(payload, dict):
        return prices
    for model_data in payload.get("data") or []:
        if not isinstance(model_data, dict):
            continue
        model_id = model_data.get("id")
        pricing = model_data.get("pricing") or {}
        if not model_id:
            continue
        try:
            prompt = float(pricing["prompt"]) * 1_000_000
            completion = float(pricing["completion"]) * 1_000_000
        except (KeyError, TypeError, ValueError):
            continue
        if prompt >= 0 and completion >= 0:
            prices[model_id] = {"prompt": prompt, "completion": completion}
    return prices


def clear_openrouter_pricing_cache() -> None:
    """Clear the live OpenRouter price cache (primarily useful in tests)."""
    _get_openrouter_prices.cache_clear()


def get_model_pricing(
    model: str, provider: Optional[str] = None
) -> Optional[Dict[str, float]]:
    """Resolve standard input/output rates for a model.

    OpenRouter is detected either from ``provider`` or from its
    ``provider/model`` identifier format. Live catalog data takes precedence;
    local entries remain available as an offline fallback.
    """
    normalized_provider = (provider or "").strip().lower()
    is_openrouter_model = normalized_provider == "openrouter" or (
        not normalized_provider and "/" in model
    )
    if is_openrouter_model:
        live_pricing = _get_openrouter_prices().get(model)
        if live_pricing is not None:
            return live_pricing.copy()

    configured_pricing = MODEL_PRICES.get(model)
    return configured_pricing.copy() if configured_pricing is not None else None


def openai_api_calculate_cost(
    usage: UsageProtocol,
    model: str = "gpt-4o",
    provider: Optional[str] = None,
) -> float:
    """
    Calculate the cost of API usage based on token consumption.

    Parameters:
        usage (UsageProtocol): An object with token usage details, specifically:
            - prompt_tokens (int): Number of tokens used in the prompt.
            - completion_tokens (int): Number of tokens used in the completion.
            - total_tokens (int): Total tokens used (prompt + completion).
        model (str): The model name (default: "gpt-4o").
        provider (str, optional): Provider name. Supplying ``"openrouter"``
            enables live OpenRouter pricing even for unusual identifiers.

    Returns:
        float: The total API usage cost in USD, rounded to 6 decimal places.
                For unknown models, returns a generic estimate based on total tokens.

    Example:
        >>> class MockUsage:
        ...     prompt_tokens = 1000
        ...     completion_tokens = 500
        ...     total_tokens = 1500
        ...
        >>> usage = MockUsage()
        >>> openai_api_calculate_cost(usage, model="gpt-4o")
        0.0075

    Notes:
        - Direct-provider prices are standard rates from ``MODEL_PRICES``.
        - OpenRouter prices are refreshed from its public catalog, with static
          values used when the catalog cannot be reached.
        - Cached inputs, batches, tools, promotions, long-context tiers, taxes,
          and provider-specific surcharges are not included.
        - Unknown models retain the legacy generic estimate of $1 per 1M tokens.
    """
    pricing = get_model_pricing(model, provider=provider)
    if not pricing:
        estimated_cost = round(usage.total_tokens / 1_000_000, 6)
        if model not in _WARNED_UNKNOWN_MODELS:
            warnings.warn(
                f"No pricing data is available for model {model!r}; using the "
                "$1 per million total-token fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
            _WARNED_UNKNOWN_MODELS.add(model)

        return estimated_cost

    # Use exact pricing for known models
    # /!\ Prices stored as dollars per million tokens ( $/M tokens )
    prompt_cost: float = usage.prompt_tokens * pricing["prompt"] / 1_000_000
    completion_cost: float = usage.completion_tokens * pricing["completion"] / 1_000_000
    calculated_cost: float = round(prompt_cost + completion_cost, 6)

    return calculated_cost
