"""The LLM provider contract, plus a shared implementation for OpenAI-compatible chat APIs.

To add a provider, drop a ``.py`` file in ``plugins/llm/`` containing a subclass of
:class:`LLMProvider` (or :class:`OpenAICompatibleProvider`) with a unique ``name``; nothing else in the
project needs to change. See ``plugins/llm/llm-openai.py`` for the smallest useful example.

Providers never raise for expected problems. ``complete`` returns the model's text, or a string that
starts with one of :data:`ERROR_PREFIXES` so the shell can show it as an error instead of chat text.
"""
import http.client
import importlib.util
import json
import os
import re
from abc import ABC, abstractmethod

from ..netutil import (display_url, error_text, http_request, models_listed, redact)
from ..settings import ENV_CONFIG, number, setting

ERROR_PREFIXES = ("ERROR_CONNECTION_FAILED", "ERROR_TIMEOUT", "ERROR_AUTH", "ERROR_HTTP", "ERROR_CONFIG")
CONNECT_TIMEOUT = 10.0
PREFLIGHT_TIMEOUT = 15.0


def flatten_messages(messages):
    """A conversation as one prompt, for providers that can only take a single prompt."""
    if len(messages) == 1:
        return messages[0]["content"]
    labels = {"user": "User", "assistant": "Assistant"}
    return "\n\n".join(f"{labels.get(m['role'], m['role'])}: {m['content']}" for m in messages)


def as_messages(value):
    """Accepts a plain prompt string or a message list and returns a message list."""
    return [{"role": "user", "content": value}] if isinstance(value, str) else list(value)


class ProviderConfig:
    """Settings view handed to a provider: per-agent options first, then environment/.env."""

    def __init__(self, options=None):
        self.options = {str(k).lower(): v for k, v in dict(options or {}).items()}

    def option(self, name, default=None):
        value = self.options.get(name)
        return default if value in (None, "") else value

    def get(self, key, default="", env=False, option=None):
        """Per-agent option (if ``option`` given and set) > real env (if ``env``) > .env > default."""
        if option is not None:
            value = self.option(option)
            if value is not None:
                return value
        return setting(key, default, env=env)

    def first(self, keys, default="", env=True):
        """First non-empty value among several setting names (for example two key variable names)."""
        for key in keys:
            value = setting(key, "", env=env)
            if str(value).strip():
                return str(value).strip()
        return default

    def api_key(self, keys):
        """Resolves a secret: ``api_key_env`` option (names a variable), else the first of ``keys``."""
        named = self.option("api_key_env")
        if named:
            return str(setting(str(named), "", env=True)).strip()
        return self.first(keys)


class LLMProvider(ABC):
    """One LLM backend. Instances are cheap and are created per agent."""

    name = ""            # id used in LLM_PROVIDER and in agents.json ("llm": {"provider": name})
    label = ""           # human-readable name
    description = ""
    requires = ()        # pip packages needed (empty for the standard-library providers)
    import_names = ()    # import names matching `requires` when they differ (e.g. mem0ai -> mem0)
    local = False        # True when inference runs on this machine (no data leaves it)
    api_version = 1

    def __init__(self, config=None):
        if not (type(self)._overrides_chat or type(self)._overrides_complete):
            raise TypeError(f"{type(self).__name__} must implement chat() (or complete())")
        self.config = config or ProviderConfig()
        self.model = ""
        self.timeout = 120.0
        self.setup()

    def setup(self):
        """Reads settings into attributes. Called once from ``__init__``."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._overrides_chat = cls.chat is not LLMProvider.chat
        cls._overrides_complete = cls.complete is not LLMProvider.complete

    def complete(self, system_prompt, user_prompt):
        """Single-turn convenience: one user message. Returns the reply text, or an ``ERROR_*`` string."""
        return self.chat(system_prompt, [{"role": "user", "content": user_prompt}])

    def chat(self, system_prompt, messages):
        """Multi-turn: ``messages`` is a list of {"role": "user"|"assistant", "content": str}, oldest first and
        ending with a user message. Returns the reply text, or an ``ERROR_*`` string.

        A provider implements ``chat`` (preferred). One that only implements ``complete`` still works: the
        conversation is flattened into a single prompt."""
        return self.complete(system_prompt, flatten_messages(messages))

    def secrets(self):
        """Secret values to redact from anything shown or logged."""
        return []

    def status_lines(self, check=True):
        """Human-readable description (and optionally a live probe). Must never show secrets."""
        return [f"🔌 LLM backend: {self.label or self.name}", f"   Model    : {self.model or '(not set)'}"]

    @classmethod
    def availability(cls):
        """(ok, message): are the optional pip packages this provider needs installed?"""
        names = cls.import_names or tuple(p.split("[")[0].replace("-", "_") for p in cls.requires)
        missing = [p for p, mod in zip(cls.requires, names) if importlib.util.find_spec(mod) is None]
        if missing:
            return False, f"missing pip package(s): {', '.join(missing)}"
        return True, "ready"


class OpenAICompatibleProvider(LLMProvider):
    """Shared logic for the many services that speak ``POST {base}/chat/completions``.

    A concrete provider usually only sets the class attributes below.
    """

    # Subclass configuration ------------------------------------------------------------------
    default_base_url = ""          # full base INCLUDING the API prefix, e.g. https://api.openai.com/v1
    base_url_key = ""              # setting name for an override, e.g. OPENAI_BASE_URL
    api_key_keys = ()              # setting names tried in order for the secret
    model_key = ""                 # setting name for the model, e.g. OPENAI_MODEL
    timeout_key = ""               # optional setting name for the read timeout
    max_tokens_key = ""            # optional setting name for the reply limit
    temperature_key = ""           # optional setting name for the temperature
    max_tokens_param = "max_tokens"
    default_timeout = 120.0
    default_max_tokens = 4096
    default_temperature = None     # None = leave to the provider's default
    chat_path = "/chat/completions"
    models_path = "/models"
    retry_without = ()             # body keys to drop and retry once if the server answers HTTP 400
    needs_key = True

    # ---------------------------------------------------------------------------------------
    def setup(self):
        cfg = self.config
        self.base = self.resolve_base()
        self.api_key = cfg.api_key(self.api_key_keys)
        self.model = str(cfg.get(self.model_key, "", env=True, option="model")).strip() if self.model_key else str(cfg.option("model", "") or "")
        self.timeout = number(cfg.get(self.timeout_key, "", env=True, option="timeout") if self.timeout_key else cfg.option("timeout"),
                              self.default_timeout)
        self.max_tokens = number(cfg.get(self.max_tokens_key, "", env=True, option="max_tokens") if self.max_tokens_key else cfg.option("max_tokens"),
                                 self.default_max_tokens, int)
        raw_temp = cfg.get(self.temperature_key, "", env=True, option="temperature") if self.temperature_key else cfg.option("temperature")
        self.temperature = number(raw_temp, self.default_temperature)

    def resolve_base(self):
        raw = self.config.get(self.base_url_key, "", env=True, option="base_url") if self.base_url_key else self.config.option("base_url", "")
        return (str(raw).strip() or self.default_base_url).rstrip("/")

    # Hooks ----------------------------------------------------------------------------------
    def secrets(self):
        return [self.api_key] if self.api_key else []

    def config_problem(self):
        """An ERROR_CONFIG string if the provider cannot run as configured, else None."""
        if not self.base:
            return f"ERROR_CONFIG: {self.label} needs a base URL ({self.base_url_key or 'base_url option'})."
        if self.needs_key and not self.api_key:
            return f"ERROR_CONFIG: {self.label} needs an API key ({' or '.join(self.api_key_keys) or 'api_key_env option'})."
        if not self.model:
            return f"ERROR_CONFIG: {self.label} needs a model name ({self.model_key or 'model option'})."
        return None

    def request_headers(self):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        headers.update(self.extra_headers())
        return headers

    def extra_headers(self):
        return {}

    def signed_headers(self, method, url, body):
        """Headers for one concrete request. Override when the headers depend on the body (request signing)."""
        return self.request_headers()

    def chat_url(self):
        return self.base + self.chat_path

    def build_body(self, system_prompt, messages):
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}] + as_messages(messages),
            self.max_tokens_param: self.max_tokens,
        }
        if self.temperature is not None:
            body["temperature"] = self.temperature
        body.update(self.extra_body())
        return body

    def extra_body(self):
        return {}

    def parse_response(self, text):
        content = json.loads(text)["choices"][0]["message"]["content"]
        return (content or "").strip() if isinstance(content, (str, type(None))) else str(content)

    def failure(self, status, body_text):
        """Maps a non-2xx answer to the shell's ERROR_* convention (secret redacted)."""
        where = display_url(self.base)
        if status in (401, 403):
            hint = f" Check {self.api_key_keys[0]}." if self.api_key_keys else ""
            return f"ERROR_AUTH: {self.label} at {where} rejected the API key (HTTP {status}).{hint}"
        hint = ""
        if status in (301, 302, 307, 308):
            hint = " The server redirected the request; check whether the base URL should use https:// instead of http://."
        return (f"ERROR_HTTP: {self.label} at {where} returned an error (HTTP {status}): "
                f"{error_text(body_text, self.secrets())}{hint}")

    # The request ------------------------------------------------------------------------------
    def chat(self, system_prompt, messages):
        problem = self.config_problem()
        if problem:
            return problem
        url = self.chat_url()
        body = self.build_body(system_prompt, messages)
        try:
            status, text = http_request("POST", url, self.signed_headers("POST", url, body), body,
                                        CONNECT_TIMEOUT, self.timeout)
            if status == 400 and any(key in body for key in self.retry_without):
                # A backend that rejects provider-specific extras: retry once without them.
                for key in self.retry_without:
                    body.pop(key, None)
                status, text = http_request("POST", url, self.signed_headers("POST", url, body), body,
                                            CONNECT_TIMEOUT, self.timeout)
        except ValueError as e:
            return f"ERROR_CONFIG: {self.base_url_key or 'base_url'} is invalid: {e}."
        except TimeoutError:
            return (f"ERROR_TIMEOUT: {self.label} at {display_url(self.base)} did not answer within "
                    f"{self.timeout:g}s (raise the timeout setting, but keep it below any reverse proxy's own timeout).")
        except (OSError, http.client.HTTPException) as e:
            return (f"ERROR_CONNECTION_FAILED: Could not reach {self.label} at {display_url(self.base)}. "
                    f"({self.redact(str(e))})")
        if not 200 <= status < 300:
            return self.failure(status, text)
        try:
            return self.parse_response(text)
        except (ValueError, KeyError, IndexError, TypeError) as e:
            return f"ERROR_PARSING: unexpected {self.label} response shape ({type(e).__name__})."

    def redact(self, text):
        for secret in self.secrets():
            text = redact(text, secret)
        return text

    # Status ---------------------------------------------------------------------------------
    def status_lines(self, check=True):
        key_state = "set" if self.api_key else ("NOT SET" if self.needs_key else "not needed")
        lines = [f"🔌 LLM backend: {self.label}",
                 f"   Base URL : {display_url(self.base) or '(not set)'}",
                 f"   Model    : {self.model or '(not set)'}",
                 f"   API key  : {key_state}",
                 f"   Timeout  : {self.timeout:g}s read, {CONNECT_TIMEOUT:g}s connect"]
        if not self.base or (self.needs_key and not self.api_key):
            lines.append(f"❌ {self.config_problem().split(': ', 1)[-1]}")
            return lines
        if not self.model:
            lines.append(f"⚠️ No model set. Set {self.model_key or 'the model option'}.")
        if check:
            lines += self.probe()
        return lines

    def probe(self):
        """GET the models list: proves reachability and credentials, and warns about an unknown model."""
        url = self.base + self.models_path
        try:
            status, body = http_request("GET", url, self.request_headers(), None, CONNECT_TIMEOUT, PREFLIGHT_TIMEOUT)
        except ValueError as e:
            return [f"❌ {self.base_url_key or 'base_url'} is invalid: {e}."]
        except (OSError, http.client.HTTPException) as e:
            return [f"❌ Cannot reach {self.label} at {display_url(self.base)}: {self.redact(str(e))}"]
        if 200 <= status < 300:
            lines = [f"✅ {self.label} is reachable (HTTP {status})."]
            listed = models_listed(body)
            if listed is not None and self.model not in listed:
                lines.append(f"⚠️ Model '{self.model}' is not in the provider's model list. Check {self.model_key or 'the model option'}"
                             " (a router or proxy with wildcard routes may still accept it).")
            return lines
        return [f"❌ {self.failure(status, body)}"]


class UnavailableProvider(LLMProvider):
    """Stands in for a provider that is unknown or failed to start, so the shell keeps running and the
    agent reports the problem when used."""

    name = ""

    def __init__(self, reason, config=None):
        self.reason = reason
        super().__init__(config)

    def chat(self, system_prompt, messages):
        return f"ERROR_CONFIG: {self.reason}"

    def status_lines(self, check=True):
        return [f"❌ {self.reason}"]
