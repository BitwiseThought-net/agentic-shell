"""LLM provider factory.

    from agentic_shell import llm
    provider = llm.create_provider({"provider": "anthropic", "model": "..."})   # or None / "openai"
    text = provider.complete(system_prompt, user_prompt)

Providers are discovered from ``plugins/llm/*.py`` (see ``agentic_shell.plugins``). Nothing here knows
about any specific provider.
"""
from ..plugins import PluginRegistry
from ..settings import setting
from .base import (CONNECT_TIMEOUT, ERROR_PREFIXES, LLMProvider, OpenAICompatibleProvider, ProviderConfig,
                   UnavailableProvider, as_messages, flatten_messages)

registry = PluginRegistry("llm", LLMProvider)


def discover(roots=None):
    return registry.discover(roots)


def default_provider_name():
    """(name, note): LLM_PROVIDER if it names a known provider, else LiteLLM when LITELLM_BASE_URL is
    set, else local Ollama. `note` explains an unknown LLM_PROVIDER value."""
    registry.ensure_discovered()
    requested = str(setting("LLM_PROVIDER", "", env=True)).strip().lower()
    if requested in registry.providers:
        return requested, ""
    auto = "litellm" if str(setting("LITELLM_BASE_URL", "", env=True)).strip() else "ollama"
    note = ""
    if requested:
        note = (f"Unknown LLM_PROVIDER '{requested}' (available: {', '.join(registry.names()) or 'none'}); "
                f"auto-selected '{auto}'.")
    return auto, note


def parse_spec(spec):
    """Normalises an agent's ``llm`` setting (None, "name", or {"provider": ..., options...})."""
    default_name, note = default_provider_name()
    if spec is None or spec == "" or spec == {}:
        return default_name, {}, note
    if isinstance(spec, str):
        return spec.strip().lower() or default_name, {}, ""
    if isinstance(spec, dict):
        options = {k: v for k, v in spec.items() if k != "provider"}
        nested = options.pop("options", None)
        if isinstance(nested, dict):
            options = {**nested, **options}
        name = str(spec.get("provider") or "").strip().lower()
        return (name or default_name), options, ("" if name else note)
    return default_name, {}, f"Ignored invalid llm setting {spec!r}."


def create_provider(spec=None):
    """Builds the provider for ``spec``. Never raises: problems become an UnavailableProvider whose
    replies are ERROR_CONFIG messages, so one bad agent cannot stop the shell."""
    name, options, note = parse_spec(spec)
    cls = registry.get(name)
    if cls is None:
        provider = UnavailableProvider(f"Unknown LLM provider '{name}'. Available: {', '.join(registry.names()) or 'none'}.")
    else:
        ok, message = cls.availability()
        if not ok:
            provider = UnavailableProvider(f"LLM provider '{name}' is unavailable: {message}.")
        else:
            try:
                provider = cls(ProviderConfig(options))
            except Exception as error:  # a plugin bug must not crash the shell
                provider = UnavailableProvider(f"LLM provider '{name}' failed to start: {type(error).__name__}: {error}.")
    provider.selection_note = note
    provider.provider_name = name
    return provider


def status_lines(spec=None, check=True):
    provider = create_provider(spec)
    lines = [f"⚠️ {provider.selection_note}"] if provider.selection_note else []
    return lines + provider.status_lines(check)


def describe_plugins():
    """Lines for `shell:plugins`: every discovered LLM provider, where it came from, and any load error."""
    registry.ensure_discovered()
    lines = []
    for name in registry.names():
        cls = registry.providers[name]
        ok, message = cls.availability()
        lines.append(f"  {'✅' if ok else '⚠️'} {name:<12} {cls.label or name} — {cls.description or ''} "
                     f"[{'local' if cls.local else 'remote'}]" + ("" if ok else f"  ({message})"))
    for path, message in registry.errors:
        lines.append(f"  ❌ {path}: {message}")
    return lines
