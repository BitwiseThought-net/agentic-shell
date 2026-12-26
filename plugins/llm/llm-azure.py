"""Azure OpenAI / Azure AI Foundry (OpenAI-compatible deployments).

POST {endpoint}/openai/deployments/{deployment}/chat/completions?api-version=... with an `api-key` header.
Settings: AZURE_OPENAI_ENDPOINT (e.g. https://<resource>.openai.azure.com), AZURE_OPENAI_API_KEY,
AZURE_OPENAI_DEPLOYMENT (the deployment name; the per-agent `model` option works too),
AZURE_OPENAI_API_VERSION (default 2024-10-21), AZURE_OPENAI_TIMEOUT, AZURE_OPENAI_MAX_TOKENS,
AZURE_OPENAI_TEMPERATURE.
"""
import urllib.parse

from agentic_shell.llm.base import OpenAICompatibleProvider


class AzureOpenAIProvider(OpenAICompatibleProvider):
    name = "azure"
    label = "Azure OpenAI / AI Foundry"
    description = "Azure OpenAI and Azure AI Foundry OpenAI-compatible deployments"
    base_url_key = "AZURE_OPENAI_ENDPOINT"
    api_key_keys = ("AZURE_OPENAI_API_KEY",)
    model_key = "AZURE_OPENAI_DEPLOYMENT"
    timeout_key = "AZURE_OPENAI_TIMEOUT"
    max_tokens_key = "AZURE_OPENAI_MAX_TOKENS"
    temperature_key = "AZURE_OPENAI_TEMPERATURE"
    max_tokens_param = "max_completion_tokens"

    def setup(self):
        super().setup()
        self.api_version = str(self.config.get("AZURE_OPENAI_API_VERSION", "", env=True)).strip() or "2024-10-21"

    def request_headers(self):
        headers = {"api-key": self.api_key}
        headers.update(self.extra_headers())
        return headers

    def chat_url(self):
        deployment = urllib.parse.quote(self.model, safe="")
        return f"{self.base}/openai/deployments/{deployment}/chat/completions?api-version={self.api_version}"

    def build_body(self, system_prompt, user_prompt):
        body = super().build_body(system_prompt, user_prompt)
        body.pop("model", None)  # the deployment is in the URL
        return body

    def probe(self):
        self.models_path = f"/openai/models?api-version={self.api_version}"
        lines = super().probe()
        # /openai/models lists base models, not your deployments, so the "model not listed" hint is noise here.
        return [ln for ln in lines if "not in the provider's model list" not in ln]
