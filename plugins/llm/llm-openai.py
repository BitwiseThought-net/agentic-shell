"""OpenAI: OpenAI API (also any OpenAI-compatible server via OPENAI_BASE_URL).

Settings: OPENAI_API_KEY, OPENAI_MODEL (required), OPENAI_BASE_URL, OPENAI_TIMEOUT, OPENAI_MAX_TOKENS, OPENAI_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class OpenaiProvider(OpenAICompatibleProvider):
    name = "openai"
    label = "OpenAI"
    description = "OpenAI API (also any OpenAI-compatible server via OPENAI_BASE_URL)"
    default_base_url = "https://api.openai.com/v1"
    base_url_key = "OPENAI_BASE_URL"
    api_key_keys = ('OPENAI_API_KEY',)
    model_key = "OPENAI_MODEL"
    timeout_key = "OPENAI_TIMEOUT"
    max_tokens_key = "OPENAI_MAX_TOKENS"
    temperature_key = "OPENAI_TEMPERATURE"
    max_tokens_param = "max_completion_tokens"   # accepted by current chat models, incl. reasoning models
