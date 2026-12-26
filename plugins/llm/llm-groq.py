"""Groq: Groq inference.

Settings: GROQ_API_KEY, GROQ_MODEL (required), GROQ_BASE_URL, GROQ_TIMEOUT, GROQ_MAX_TOKENS, GROQ_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class GroqProvider(OpenAICompatibleProvider):
    name = "groq"
    label = "Groq"
    description = "Groq inference"
    default_base_url = "https://api.groq.com/openai/v1"
    base_url_key = "GROQ_BASE_URL"
    api_key_keys = ('GROQ_API_KEY',)
    model_key = "GROQ_MODEL"
    timeout_key = "GROQ_TIMEOUT"
    max_tokens_key = "GROQ_MAX_TOKENS"
    temperature_key = "GROQ_TEMPERATURE"
