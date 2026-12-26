"""Together AI: Together AI inference.

Settings: TOGETHER_API_KEY, TOGETHER_MODEL (required), TOGETHER_BASE_URL, TOGETHER_TIMEOUT, TOGETHER_MAX_TOKENS, TOGETHER_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class TogetherProvider(OpenAICompatibleProvider):
    name = "together"
    label = "Together AI"
    description = "Together AI inference"
    default_base_url = "https://api.together.xyz/v1"
    base_url_key = "TOGETHER_BASE_URL"
    api_key_keys = ('TOGETHER_API_KEY',)
    model_key = "TOGETHER_MODEL"
    timeout_key = "TOGETHER_TIMEOUT"
    max_tokens_key = "TOGETHER_MAX_TOKENS"
    temperature_key = "TOGETHER_TEMPERATURE"
