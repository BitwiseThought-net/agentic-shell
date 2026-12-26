"""Anthropic Messages API (native): POST /v1/messages with x-api-key.

Settings: ANTHROPIC_API_KEY, ANTHROPIC_MODEL (required), ANTHROPIC_BASE_URL, ANTHROPIC_TIMEOUT,
ANTHROPIC_MAX_TOKENS (default 4096; the API requires a value), ANTHROPIC_TEMPERATURE, ANTHROPIC_VERSION
(the anthropic-version header, default 2023-06-01).
"""
import json

from agentic_shell.llm.base import OpenAICompatibleProvider


class AnthropicProvider(OpenAICompatibleProvider):
    name = "anthropic"
    label = "Anthropic"
    description = "Anthropic Messages API (Claude)"
    default_base_url = "https://api.anthropic.com"
    base_url_key = "ANTHROPIC_BASE_URL"
    api_key_keys = ("ANTHROPIC_API_KEY",)
    model_key = "ANTHROPIC_MODEL"
    timeout_key = "ANTHROPIC_TIMEOUT"
    max_tokens_key = "ANTHROPIC_MAX_TOKENS"
    temperature_key = "ANTHROPIC_TEMPERATURE"
    chat_path = "/v1/messages"
    models_path = "/v1/models"

    def request_headers(self):
        version = str(self.config.get("ANTHROPIC_VERSION", "", env=True)).strip() or "2023-06-01"
        headers = {"x-api-key": self.api_key, "anthropic-version": version}
        headers.update(self.extra_headers())
        return headers

    def build_body(self, system_prompt, user_prompt):
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def parse_response(self, text):
        blocks = json.loads(text)["content"]
        return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
