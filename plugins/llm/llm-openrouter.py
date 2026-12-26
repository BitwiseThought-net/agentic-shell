"""OpenRouter: one API key for many hosted models.

Settings: OPENROUTER_API_KEY, OPENROUTER_MODEL (required, e.g. "vendor/model-name"), OPENROUTER_BASE_URL,
OPENROUTER_TIMEOUT, OPENROUTER_MAX_TOKENS, OPENROUTER_TEMPERATURE. Optional attribution headers:
OPENROUTER_SITE_URL (sent as HTTP-Referer) and OPENROUTER_APP_NAME (sent as X-Title).
"""
from agentic_shell.llm.base import OpenAICompatibleProvider


class OpenRouterProvider(OpenAICompatibleProvider):
    name = "openrouter"
    label = "OpenRouter"
    description = "OpenRouter model router"
    default_base_url = "https://openrouter.ai/api/v1"
    base_url_key = "OPENROUTER_BASE_URL"
    api_key_keys = ("OPENROUTER_API_KEY",)
    model_key = "OPENROUTER_MODEL"
    timeout_key = "OPENROUTER_TIMEOUT"
    max_tokens_key = "OPENROUTER_MAX_TOKENS"
    temperature_key = "OPENROUTER_TEMPERATURE"

    def extra_headers(self):
        headers = {}
        site = str(self.config.get("OPENROUTER_SITE_URL", "", env=True)).strip()
        app = str(self.config.get("OPENROUTER_APP_NAME", "", env=True)).strip()
        if site:
            headers["HTTP-Referer"] = site
        if app:
            headers["X-Title"] = app
        return headers
