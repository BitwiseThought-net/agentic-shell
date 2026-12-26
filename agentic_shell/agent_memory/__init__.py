"""Memory provider factory.

    from agentic_shell import memory
    mem = memory.build({"provider": "sqlite", "options": {"path": "mem.db"}}, "dev", base_dir=".")

Providers are discovered from ``plugins/agent_memory/*.py`` (see ``agentic_shell.plugins``). Nothing here knows
about any specific provider, so adding a backend never touches this file.
"""
from ..plugins import PluginRegistry
from .base import (ALL_CAPABILITIES, ComposedMemory, MemoryContext, MemoryProvider, MemoryRecord, NullMemory,
                   rank_by_keywords, safe_name)

registry = PluginRegistry("memory", MemoryProvider, folder="agent_memory")


class MemoryUnavailable(Exception):
    """The configured memory could not be created (unknown provider, missing package, bad options...)."""


def discover(roots=None):
    return registry.discover(roots)


def normalize_spec(spec):
    """Accepts None, "name" or a dict; returns a dict with a lower-cased ``provider`` or None."""
    if spec in (None, "", {}, False):
        return None
    if isinstance(spec, str):
        spec = {"provider": spec}
    if not isinstance(spec, dict):
        raise MemoryUnavailable(f"invalid memory setting {spec!r} (use a provider name or an object)")
    spec = dict(spec)
    name = str(spec.get("provider") or "").strip().lower()
    if not name:
        raise MemoryUnavailable("the memory setting needs a \"provider\" name")
    spec["provider"] = name
    options = spec.get("options") or {}
    if not isinstance(options, dict):
        raise MemoryUnavailable("memory \"options\" must be an object")
    spec["options"] = options
    return spec


def _instantiate(name, agent, options, context):
    cls = registry.get(name)
    if cls is None:
        raise MemoryUnavailable(f"unknown memory provider '{name}' (available: {', '.join(registry.names()) or 'none'})")
    ok, message = cls.availability()
    if not ok:
        raise MemoryUnavailable(f"memory provider '{name}' is unavailable: {message}")
    try:
        return cls(agent, options, context)
    except Exception as error:
        raise MemoryUnavailable(f"memory provider '{name}' failed to start: {type(error).__name__}: {error}")


def build(spec, agent, base_dir=".", default_dir="memory"):
    """Creates the memory for one agent. Raises MemoryUnavailable with a readable reason; the caller
    decides what to do (the shell warns and runs the agent without memory)."""
    spec = normalize_spec(spec)
    if spec is None:
        return NullMemory()
    context = MemoryContext(base_dir=base_dir, default_dir=default_dir)
    primary = _instantiate(spec["provider"], agent, spec["options"], context)
    fallback = None
    if not ALL_CAPABILITIES <= set(primary.capabilities):
        fallback_name = spec.get("fallback", "file")
        if fallback_name not in (None, False, "", "none"):
            fallback = _instantiate(str(fallback_name).lower(), agent, spec.get("fallback_options") or {}, context)
    return ComposedMemory(primary, fallback)


def describe_plugins():
    registry.ensure_discovered()
    lines = []
    for name in registry.names():
        cls = registry.providers[name]
        ok, message = cls.availability()
        caps = ",".join(sorted(cls.capabilities))
        lines.append(f"  {'✅' if ok else '⚠️'} {name:<10} {cls.label or name} — {cls.description or ''} [{caps}]"
                     + ("" if ok else f"  ({message})"))
    for path, message in registry.errors:
        lines.append(f"  ❌ {path}: {message}")
    return lines
