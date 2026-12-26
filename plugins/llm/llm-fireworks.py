"""Fireworks AI: Fireworks AI inference.

Settings: FIREWORKS_API_KEY, FIREWORKS_MODEL (required, e.g. accounts/<acct>/models/<name>), FIREWORKS_BASE_URL, FIREWORKS_TIMEOUT, FIREWORKS_MAX_TOKENS, FIREWORKS_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class FireworksProvider(OpenAICompatibleProvider):
    name = "fireworks"
    label = "Fireworks AI"
    description = "Fireworks AI inference"
    default_base_url = "https://api.fireworks.ai/inference/v1"
    base_url_key = "FIREWORKS_BASE_URL"
    api_key_keys = ('FIREWORKS_API_KEY',)
    model_key = "FIREWORKS_MODEL"
    timeout_key = "FIREWORKS_TIMEOUT"
    max_tokens_key = "FIREWORKS_MAX_TOKENS"
    temperature_key = "FIREWORKS_TEMPERATURE"
