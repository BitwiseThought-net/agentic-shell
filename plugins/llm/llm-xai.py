"""xAI: xAI API (Grok).

Settings: XAI_API_KEY, XAI_MODEL (required), XAI_BASE_URL, XAI_TIMEOUT, XAI_MAX_TOKENS, XAI_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class XaiProvider(OpenAICompatibleProvider):
    name = "xai"
    label = "xAI"
    description = "xAI API (Grok)"
    default_base_url = "https://api.x.ai/v1"
    base_url_key = "XAI_BASE_URL"
    api_key_keys = ('XAI_API_KEY',)
    model_key = "XAI_MODEL"
    timeout_key = "XAI_TIMEOUT"
    max_tokens_key = "XAI_MAX_TOKENS"
    temperature_key = "XAI_TEMPERATURE"
