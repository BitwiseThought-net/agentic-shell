"""Google Gemini: Gemini API through Google's OpenAI-compatible endpoint.

Settings: GEMINI_API_KEY (or GOOGLE_API_KEY), GEMINI_MODEL (required), GEMINI_BASE_URL, GEMINI_TIMEOUT, GEMINI_MAX_TOKENS, GEMINI_TEMPERATURE.
(Per-agent options in agents.json: model, base_url, timeout, max_tokens, temperature, api_key_env.)
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class GeminiProvider(OpenAICompatibleProvider):
    name = "gemini"
    label = "Google Gemini"
    description = "Gemini API through Google's OpenAI-compatible endpoint"
    default_base_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    base_url_key = "GEMINI_BASE_URL"
    api_key_keys = ('GEMINI_API_KEY', 'GOOGLE_API_KEY')
    model_key = "GEMINI_MODEL"
    timeout_key = "GEMINI_TIMEOUT"
    max_tokens_key = "GEMINI_MAX_TOKENS"
    temperature_key = "GEMINI_TEMPERATURE"
