"""
Module for handling LLM configuration functionality in the Streamlit app.

This module handles:
- Selecting an LLM provider (OpenAI, Anthropic, Gemini, Together, OpenRouter, Azure).
- Entering or loading the provider’s API key.
- Choosing a model depending on the provider.
- Configuring advanced parameters such as temperature and max tokens.
- Setting Gemini-specific options (system instruction and thinking credits).

The function `configure_llm(...)` updates `app_instance` with:
    - app_instance.llm_client
    - app_instance.selected_model
    - app_instance.temperature
    - app_instance.max_tokens
    - (Gemini only) system instruction + thinking credits

Returns the instantiated LLM client, or None if configuration is incomplete.
"""

import streamlit as st
from typing import Any, Optional, Sequence

from qualitative_analysis import get_llm_client
import qualitative_analysis.config as config
from qualitative_analysis.cost_estimation import get_model_pricing


CUSTOM_MODEL_OPTION = "Enter a custom model ID..."


def _sync_choice_widget_state(
    *,
    widget_key: str,
    valid_options: Sequence[Any],
    default_value: Optional[Any] = None,
) -> None:
    """
    Keep a keyed selectbox/radio aligned with the currently valid options.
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


def _sync_number_widget_state(
    *,
    widget_key: str,
    default_value: int,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> None:
    """
    Clamp numeric widget session state when bounds change across reruns.
    """
    current_value = st.session_state.get(widget_key, default_value)

    try:
        numeric_value = int(current_value)
    except (TypeError, ValueError):
        numeric_value = default_value

    if min_value is not None and numeric_value < min_value:
        numeric_value = min_value
    if max_value is not None and numeric_value > max_value:
        numeric_value = max_value

    st.session_state[widget_key] = numeric_value


def _select_curated_or_custom_model(
    *,
    app_instance: Any,
    provider: str,
    model_key: str,
    model_options: Sequence[str],
    step_number: int,
    custom_placeholder: str,
) -> Optional[str]:
    """Render curated choices while retaining support for every model ID."""
    options = [*model_options, CUSTOM_MODEL_OPTION]
    current_model = getattr(app_instance, "selected_model", None)
    current_provider = getattr(app_instance, "selected_provider", None)
    use_current_custom = (
        isinstance(current_model, str)
        and bool(current_model.strip())
        and current_model not in model_options
        and current_provider == provider
    )
    default_value = CUSTOM_MODEL_OPTION if use_current_custom else options[0]
    if isinstance(current_model, str) and current_model in model_options:
        default_value = current_model

    _sync_choice_widget_state(
        widget_key=model_key,
        valid_options=options,
        default_value=default_value,
    )
    selected = st.selectbox("Select Model:", options, key=model_key)
    if selected != CUSTOM_MODEL_OPTION:
        return selected

    custom_model = st.text_input(
        "Custom model ID:",
        value=current_model if use_current_custom else "",
        placeholder=custom_placeholder,
        key=f"custom_model_input_{provider}_step{step_number}",
        help="Use the exact model ID published by the provider.",
    ).strip()
    if not custom_model:
        st.warning("Enter a model ID to continue.")
        return None
    return custom_model


def configure_llm(
    app_instance: Any, step_number: int = 5, purpose: str = ""
) -> Optional[Any]:
    """
    Choose the Model
    Lets the user pick the LLM provider, supply an API key (if not in .env),
    and choose a model.

    Args:
        app_instance: The QualitativeAnalysisApp instance
        step_number: The step number to display (default=5 for annotation mode)
        purpose: Optional purpose label (e.g., "for Generation", "for Annotation")

    Returns:
        The LLM client or None if configuration is incomplete
    """
    title = f"### Step {step_number}: Choose the Model"
    if purpose:
        title += f" {purpose}"
    st.markdown(title, unsafe_allow_html=True)
    with st.expander(f"Show/hide details of step {step_number}", expanded=True):
        # Dependency validation based on context
        # For annotation mode (step_number=5), check if fields are defined
        if step_number == 5 and not app_instance.selected_fields:
            st.warning(
                "⚠️ Please specify at least one field to extract in Step 4 before continuing."
            )
            return None

        # For generation mode step 3 (generation LLM), check if generation config exists
        if step_number == 3 and purpose == "for Generation":
            if (
                not hasattr(app_instance, "generation_config")
                or not app_instance.generation_config
            ):
                st.warning(
                    "⚠️ Please configure generation settings in Step 2 before continuing."
                )
                return None

        # For generation mode step 8 (annotation LLM), check if codebook and fields are defined
        if step_number == 8 and purpose == "for Annotation":
            if not app_instance.codebook or not app_instance.codebook.strip():
                st.warning("⚠️ Please provide a codebook in Step 6 before continuing.")
                return None
            if not app_instance.selected_fields:
                st.warning(
                    "⚠️ Please specify fields to extract in Step 7 before continuing."
                )
                return None

        provider_options = [
            "Select Provider",
            "OpenAI",
            "Anthropic",
            "Gemini",
            "Together",
            "OpenRouter",
            "Azure",
        ]

        # Make key unique based on step number
        provider_key = f"llm_provider_select_step{step_number}"
        _sync_choice_widget_state(
            widget_key=provider_key,
            valid_options=provider_options,
            default_value=provider_options[0],
        )

        selected_provider_display = st.selectbox(
            "Select LLM Provider:", provider_options, key=provider_key
        )

        if selected_provider_display == "Select Provider":
            st.info("ℹ️ Please select a provider to continue.")
            return None

        provider_map = {
            "OpenAI": "openai",
            "Anthropic": "anthropic",
            "Gemini": "gemini",
            "Together": "together",
            "OpenRouter": "openrouter",
            "Azure": "azure",
        }
        internal_provider = provider_map[selected_provider_display]

        # Check config for an existing API key
        existing_api_key = config.MODEL_CONFIG[internal_provider].get("api_key")

        if existing_api_key:
            st.success(f"🔑 API Key loaded from .env for {selected_provider_display}!")
            final_api_key = existing_api_key
        else:
            st.sidebar.subheader("API Key Configuration")
            api_key_placeholder = {
                "openai": "sk-...",
                "anthropic": "sk-ant-...",
                "gemini": "your-gemini-api-key",
                "together": "together-...",
                "openrouter": "sk-or-...",
                "azure": "azure-...",
            }.get(internal_provider, "Enter API Key")

            api_key = st.sidebar.text_input(
                f"Enter your {selected_provider_display} API Key",
                type="password",
                placeholder=api_key_placeholder,
            )
            st.sidebar.info(
                "🔒 Your API key is used only during this session and is never stored."
            )

            if not api_key:
                st.warning(f"Please provide your {selected_provider_display} API key.")
                st.stop()
            else:
                st.success(f"{selected_provider_display} API Key provided!")
                final_api_key = api_key

        # Update config with the final API key
        provider_config = config.MODEL_CONFIG[internal_provider].copy()
        provider_config["api_key"] = final_api_key

        # Instantiate the LLM client
        try:
            app_instance.llm_client = get_llm_client(
                provider=internal_provider, config=provider_config
            )
        except Exception as exc:
            st.error(
                f"Could not initialize the {selected_provider_display} client: {exc}"
            )
            return None

        # Select model - make keys unique based on step number
        model_key = f"llm_model_select_{internal_provider}_step{step_number}"

        if selected_provider_display == "OpenRouter":
            st.markdown(
                """
                **OpenRouter Model Selection**

                Choose a suggested model or enter any current ID in
                `provider/model-name` format. Visit [OpenRouter Models](https://openrouter.ai/models)
                for the live catalog.
                """
            )
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=config.PROVIDER_MODELS[internal_provider],
                step_number=step_number,
                custom_placeholder="anthropic/claude-sonnet-5",
            )
            if not chosen_model:
                return None
            if "/" not in chosen_model:
                st.warning(
                    "OpenRouter model IDs must use provider/model-name format "
                    "(for example, anthropic/claude-sonnet-5)."
                )
                return None

        elif selected_provider_display == "OpenAI":
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=config.PROVIDER_MODELS[internal_provider],
                step_number=step_number,
                custom_placeholder="gpt-5.6-luna",
            )
            if not chosen_model:
                return None
        elif selected_provider_display == "Anthropic":
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=config.PROVIDER_MODELS[internal_provider],
                step_number=step_number,
                custom_placeholder="claude-sonnet-5",
            )
            if not chosen_model:
                return None

        elif selected_provider_display == "Gemini":
            model_options = [
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.5-pro",
            ]
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=model_options,
                step_number=step_number,
                custom_placeholder="gemini-model-id",
            )
            if not chosen_model:
                return None
            # System instruction
            system_instruction = st.text_area(
                "System instruction (optional)",
                value=getattr(app_instance, "gemini_system_instruction", None)
                or "You are a strict and precise annotator who avoids any unnecessary leniency.",
                key=f"gemini_system_instruction_step{step_number}",
                help="High-level instructions: behavior you want Gemini to follow.",
            )
            if not system_instruction.strip():
                system_instruction = None

            # Thinking credits
            options = (
                ["Manual", "Let the model decide dynamically"]
                if chosen_model == "gemini-2.5-pro"
                else ["Turn off", "Manual", "Let the model decide dynamically"]
            )
            thinking_mode_key = f"thinking_mode_{step_number}"
            _sync_choice_widget_state(
                widget_key=thinking_mode_key,
                valid_options=options,
                default_value=options[0],
            )
            mode = st.radio(
                "Thinking credits definition",
                options,
                key=thinking_mode_key,
            )

            if chosen_model == "gemini-2.5-pro":
                min_credits = 128
                max_credits = 32768
            elif chosen_model == "gemini-2.5-flash-lite":
                min_credits = 512
                max_credits = 24576
            else:  # gemini-2.5-flash ou autres
                min_credits = 1
                max_credits = 24576

            if mode == "Let the model decide dynamically":
                dynamic_key = f"thinking_dynamic_{step_number}"
                st.session_state[dynamic_key] = -1
                thinking_input = st.number_input(
                    "Thinking credits (dynamic mode enabled)",
                    value=-1,
                    disabled=True,
                    key=dynamic_key,
                )
                thinking_credits = -1

            elif mode == "Turn off":
                off_key = f"thinking_off_{step_number}"
                st.session_state[off_key] = 0
                thinking_input = st.number_input(
                    "Thinking credits (thinking disabled)",
                    value=0,
                    disabled=True,
                    key=off_key,
                )
                thinking_credits = 0

            else:  # Manual
                manual_key = f"thinking_manual_{step_number}"
                _sync_number_widget_state(
                    widget_key=manual_key,
                    default_value=min_credits,
                    min_value=min_credits,
                    max_value=max_credits,
                )
                thinking_input = st.number_input(
                    "Thinking credits",
                    min_value=min_credits,
                    max_value=max_credits,
                    step=128,
                    value=min_credits,
                    key=manual_key,
                    help=(
                        "Controls how much internal reasoning the model is allowed to perform "
                        "before answering; higher values enable deeper reasoning but cost more tokens.  \n"
                        "⚠️ Thinking cannot be turned off for gemini-2.5-pro."
                    ),
                )
                thinking_credits = thinking_input

            app_instance.gemini_system_instruction = system_instruction
            app_instance.gemini_thinking_credits = thinking_credits
            if chosen_model not in model_options:
                st.caption(
                    "For a custom Gemini model, check that it supports the selected thinking budget and structured-output schema."
                )

        elif selected_provider_display == "Together":
            model_options = ["gpt-neoxt-chat-20B"]
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=model_options,
                step_number=step_number,
                custom_placeholder="organization/model-id",
            )
            if not chosen_model:
                return None
        else:  # Azure
            chosen_model = _select_curated_or_custom_model(
                app_instance=app_instance,
                provider=internal_provider,
                model_key=model_key,
                model_options=["gpt-4o", "gpt-4o-mini"],
                step_number=step_number,
                custom_placeholder="your-azure-deployment-name",
            )
            if not chosen_model:
                return None

        pricing = get_model_pricing(chosen_model, provider=internal_provider)
        if pricing is not None:
            st.caption(
                "Estimated standard token price: "
                f"${pricing['prompt']:g}/M input and "
                f"${pricing['completion']:g}/M output tokens."
            )
        else:
            st.caption(
                "No exact price is currently available for this model; run-cost "
                "estimates will use the documented generic fallback."
            )

    # Advanced Settings: temperature and max tokens
    with st.expander("Advanced settings"):
        temperature = st.number_input(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            step=0.1,
            value=float(
                st.session_state.get(
                    "temperature", getattr(app_instance, "temperature", 0.0)
                )
            ),
            key=f"temperature_step{step_number}",
            help="Controls how deterministic the model is: low temperature (< 0.3) gives stable, predictable outputs, while high temperature (> 0.7) produces more creative and varied responses.  \n**For annotation tasks, low temperature is recommended.**",
        )
        max_tokens = st.number_input(
            "Maximum tokens limit",
            min_value=20,
            step=40,
            value=int(
                st.session_state.get(
                    "max_tokens", getattr(app_instance, "max_tokens", 5000)
                )
            ),
            key=f"max_tokens_step{step_number}",
            help="Sets the **maximum number of tokens the model can use for one response**. This includes both internal thinking tokens (when used) and the final visible output. If the limit is too low, the model may stop early, shorten its answer, or produce errors.  \nFor **gemini-2.5-pro**, a max_token value of about **2,500** is recommended to ensure enough space for both internal thinking and output.",
        )

    app_instance.selected_model = chosen_model
    app_instance.selected_provider = internal_provider
    st.session_state["selected_model"] = chosen_model
    st.session_state["selected_provider"] = internal_provider
    app_instance.temperature = temperature
    app_instance.max_tokens = max_tokens
    st.session_state["temperature"] = temperature
    st.session_state["max_tokens"] = max_tokens

    return app_instance.llm_client
