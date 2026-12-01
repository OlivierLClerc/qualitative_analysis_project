import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from qualitative_analysis.config import PROVIDER_MODELS
from qualitative_analysis.cost_estimation import (
    clear_openrouter_pricing_cache,
    get_model_pricing,
    openai_api_calculate_cost,
)
from qualitative_analysis.model_interaction import OpenRouterLLMClient


class ModelCatalogAndPricingTests(unittest.TestCase):
    def test_openai_transport_pins_match_app_and_package_installation(self):
        root = Path(__file__).resolve().parents[1]
        requirements = (
            (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        )
        package_metadata = (root / "pyproject.toml").read_text(encoding="utf-8")
        for requirement in ("openai==1.109.1", "httpx==0.28.1"):
            self.assertIn(requirement, requirements)
            self.assertIn(f'"{requirement}"', package_metadata)

    def setUp(self):
        clear_openrouter_pricing_cache()

    def tearDown(self):
        clear_openrouter_pricing_cache()

    def test_current_openai_and_anthropic_models_are_curated(self):
        self.assertIn("gpt-5.6-luna", PROVIDER_MODELS["openai"])
        self.assertIn("gpt-5.6-terra", PROVIDER_MODELS["openai"])
        self.assertIn("gpt-5.6-sol", PROVIDER_MODELS["openai"])
        self.assertIn("claude-sonnet-5", PROVIDER_MODELS["anthropic"])
        self.assertIn("claude-opus-4-8", PROVIDER_MODELS["anthropic"])
        self.assertIn("anthropic/claude-sonnet-5", PROVIDER_MODELS["openrouter"])
        self.assertIn("openai/gpt-5.4-nano", PROVIDER_MODELS["openrouter"])
        self.assertIn("google/gemini-3.5-flash", PROVIDER_MODELS["openrouter"])

    def test_direct_provider_cost_uses_per_million_input_and_output_rates(self):
        usage = SimpleNamespace(
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            total_tokens=2_000_000,
        )

        self.assertEqual(
            openai_api_calculate_cost(usage, "gpt-5.6-luna", provider="openai"),
            7.0,
        )
        self.assertEqual(
            openai_api_calculate_cost(usage, "claude-sonnet-5", provider="anthropic"),
            18.0,
        )

    @patch("qualitative_analysis.cost_estimation.urlopen")
    def test_openrouter_price_is_loaded_from_live_catalog(self, mock_urlopen):
        payload = {
            "data": [
                {
                    "id": "vendor/new-model",
                    "pricing": {
                        "prompt": "0.0000025",
                        "completion": "0.000010",
                    },
                }
            ]
        }
        mock_urlopen.return_value = io.BytesIO(json.dumps(payload).encode("utf-8"))

        self.assertEqual(
            get_model_pricing("vendor/new-model", provider="openrouter"),
            {"prompt": 2.5, "completion": 10.0},
        )
        # The catalog is cached, so repeated completions do not repeat the request.
        get_model_pricing("vendor/new-model", provider="openrouter")
        mock_urlopen.assert_called_once()

    @patch("qualitative_analysis.cost_estimation.urlopen")
    def test_explicit_non_openrouter_provider_skips_live_lookup(self, mock_urlopen):
        self.assertIsNone(get_model_pricing("vendor/new-model", provider="together"))
        mock_urlopen.assert_not_called()

    @patch("qualitative_analysis.cost_estimation.urlopen", side_effect=OSError)
    def test_openrouter_uses_static_fallback_while_offline(self, _mock_urlopen):
        self.assertEqual(
            get_model_pricing("anthropic/claude-haiku-4.5", provider="openrouter"),
            {"prompt": 1, "completion": 5},
        )
        self.assertEqual(
            get_model_pricing("openai/gpt-5.4-nano", provider="openrouter"),
            {"prompt": 0.2, "completion": 1.25},
        )
        self.assertEqual(
            get_model_pricing("google/gemini-3.5-flash", provider="openrouter"),
            {"prompt": 1.5, "completion": 9},
        )

    def test_openrouter_gpt5_uses_supported_chat_completion_parameters(self):
        create = Mock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="response"))],
                usage=SimpleNamespace(
                    prompt_tokens=10,
                    completion_tokens=5,
                    total_tokens=15,
                ),
            )
        )
        client = OpenRouterLLMClient.__new__(OpenRouterLLMClient)
        client.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        response, usage = client.get_response(
            "Classify this", "openai/gpt-5.6-luna", max_tokens=321, temperature=0
        )

        self.assertEqual(response, "response")
        self.assertEqual(usage.total_tokens, 15)
        request = create.call_args.kwargs
        self.assertEqual(request["max_completion_tokens"], 321)
        self.assertNotIn("max_tokens", request)
        self.assertNotIn("temperature", request)


if __name__ == "__main__":
    unittest.main()
