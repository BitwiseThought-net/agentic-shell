"""A LiteLLM proxy (local or remote): OpenAI-compatible, Bearer auth, Ollama extras forwarded.

Same settings and wire contract as BitwiseThought-net/LLM-Career-Coach:
    LITELLM_BASE_URL  LITELLM_API_KEY  LITELLM_MODEL (falls back to OLLAMA_MODEL)  LITELLM_TIMEOUT (550)
    LITELLM_MAX_TOKENS (10000)  OLLAMA_NUM_CTX (16384)  LITELLM_KEEP_ALIVE (30m)
The base URL may end with / or /v1 or carry a path prefix. If the proxy rejects the Ollama-only extras
(HTTP 400) the request is retried once without them.
"""
from agentic_shell.llm.base import OpenAICompatibleProvider
from agentic_shell.netutil import normalize_base_url
from agentic_shell.settings import ENV_CONFIG, number


class LiteLLMProvider(OpenAICompatibleProvider):
    name = "litellm"
    label = "LiteLLM proxy"
    description = "Any LiteLLM proxy (OpenAI-compatible gateway to many providers)"
    base_url_key = "LITELLM_BASE_URL"
    api_key_keys = ("LITELLM_API_KEY",)
    model_key = "LITELLM_MODEL"
    timeout_key = "LITELLM_TIMEOUT"
    max_tokens_key = "LITELLM_MAX_TOKENS"
    default_timeout = 550.0
    default_max_tokens = 10000
    default_temperature = 0.3
    retry_without = ("options", "keep_alive")

    def setup(self):
        super().setup()
        if not self.model:  # historical behaviour: fall back to the Ollama model name
            self.model = str(ENV_CONFIG.get("OLLAMA_MODEL", "llama3"))
        self.num_ctx = number(self.config.get("OLLAMA_NUM_CTX", "", env=True), 16384, int)
        self.keep_alive = str(self.config.get("LITELLM_KEEP_ALIVE", "", env=True)).strip() or "30m"

    def resolve_base(self):
        raw = self.config.get("LITELLM_BASE_URL", "", env=True, option="base_url")
        root = normalize_base_url(raw)          # strips a trailing / and /v1, keeps path prefixes
        return root

    def chat_url(self):
        return self.base + "/v1" + self.chat_path

    def extra_body(self):
        return {"options": {"num_ctx": self.num_ctx}, "keep_alive": self.keep_alive}

    def probe(self):
        saved = self.models_path
        self.models_path = "/v1" + saved
        try:
            return super().probe()
        finally:
            self.models_path = saved
