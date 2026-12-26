"""Mistral AI: Mistral La Plateforme.

Settings: MISTRAL_API_KEY, MISTRAL_MODEL (required), MISTRAL_BASE_URL, MISTRAL_TIMEOUT, MISTRAL_MAX_TOKENS, MISTRAL_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class MistralProvider(OpenAICompatibleProvider):
    name = "mistral"
    label = "Mistral AI"
    description = "Mistral La Plateforme"
    default_base_url = "https://api.mistral.ai/v1"
    base_url_key = "MISTRAL_BASE_URL"
    api_key_keys = ('MISTRAL_API_KEY',)
    model_key = "MISTRAL_MODEL"
    timeout_key = "MISTRAL_TIMEOUT"
    max_tokens_key = "MISTRAL_MAX_TOKENS"
    temperature_key = "MISTRAL_TEMPERATURE"
