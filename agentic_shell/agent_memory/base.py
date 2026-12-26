"""The memory provider contract, plus the composition used to pair a provider with a fallback.

To add a memory backend, drop a ``.py`` file in ``plugins/agent_memory/`` containing a subclass of
:class:`MemoryProvider` with a unique ``name``. Agents then select it in ``agents.json``:

    "memory": {"provider": "<name>", "options": {...}}

One provider instance is created **per agent** and is bound to that agent's name, so every provider
must keep each agent's data completely separate (the shared contract tests check this).

A provider offers up to three groups of operations and lists the ones it supports in ``capabilities``:

* ``events``  - an append-only action log (``append_event`` / ``recent_events``)
* ``prompt``  - the agent's own prompt refinements, kept isolated per agent
                (``load_prompt`` / ``save_prompt`` / ``prompt_history``)
* ``facts``   - general agent memory (``remember`` / ``recall`` / ``list_memories`` / ``get_memory`` /
                ``update_memory`` / ``forget`` / ``clear``). Every provider must support this group.

Semantic memory services (graph or vector stores that extract and summarise) are a poor fit for an exact,
ordered log, so they declare only ``{"facts"}``; the factory then pairs them with a ``fallback`` provider
(default ``file``) that serves the other two groups.
"""
import hashlib
import importlib.util
import os
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

ALL_CAPABILITIES = frozenset({"events", "prompt", "facts"})


@dataclass
class MemoryRecord:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0
    created_at: str = ""


@dataclass
class MemoryContext:
    """What the factory hands every provider besides the agent name and its options."""
    base_dir: str = "."          # folder of agents.json: relative paths in options resolve against it
    default_dir: str = "memory"  # default storage folder (AGENT_MEMORY_DIR)

    def resolve(self, path):
        path = os.path.expanduser(str(path))
        return os.path.abspath(path if os.path.isabs(path) else os.path.join(self.base_dir, path))


def safe_name(name):
    """A file/namespace-safe form of an agent name. Agent names come from JSON, so they must never steer a
    path or a query. Names that are already safe are returned unchanged (so existing memory keeps its
    place); any other name gets a short hash suffix so two different names can never collide."""
    raw = str(name)
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", raw).lstrip(".")
    if cleaned == raw and cleaned:
        return cleaned
    return f"{cleaned or 'agent'}-{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:6]}"


_WORD = re.compile(r"[A-Za-z0-9_]{2,}")


def rank_by_keywords(query, records, limit):
    """Simple keyword ranking for providers without semantic search: overlap of words, ties newest first."""
    wanted = {w.lower() for w in _WORD.findall(query or "")}
    scored = []
    for position, record in enumerate(records):
        have = {w.lower() for w in _WORD.findall(record.text)}
        overlap = len(wanted & have)
        if overlap:
            scored.append((overlap, position, record))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    out = []
    for overlap, _, record in scored[:limit]:
        record.score = overlap / max(1, len(wanted))
        out.append(record)
    return out


class MemoryProvider(ABC):
    name = ""
    label = ""
    description = ""
    requires = ()          # pip packages needed (empty for the standard-library providers)
    import_names = ()      # import names matching `requires` when they differ (e.g. mem0ai -> mem0)
    capabilities = ALL_CAPABILITIES
    api_version = 1

    def __init__(self, agent, options=None, context=None):
        self.agent = str(agent)
        self.options = dict(options or {})
        self.context = context or MemoryContext()
        self.setup()

    def setup(self):
        """Open connections / read options. Raise on a fatal problem (the factory reports it)."""

    # ---- events -------------------------------------------------------------------------------
    def append_event(self, kind, line):
        raise NotImplementedError(f"{self.name} does not support the action log")

    def recent_events(self, count):
        raise NotImplementedError(f"{self.name} does not support the action log")

    # ---- prompt (isolated per agent) ------------------------------------------------------------
    def load_prompt(self):
        raise NotImplementedError(f"{self.name} does not store prompts")

    def save_prompt(self, text, action):
        raise NotImplementedError(f"{self.name} does not store prompts")

    def prompt_history(self):
        raise NotImplementedError(f"{self.name} does not store prompts")

    # ---- facts ----------------------------------------------------------------------------------
    @abstractmethod
    def remember(self, text, metadata=None):
        """Stores a fact; returns its id."""

    @abstractmethod
    def recall(self, query, limit=5):
        """Most relevant facts for ``query`` (best first)."""

    @abstractmethod
    def list_memories(self, limit=50):
        """The agent's facts, oldest first."""

    @abstractmethod
    def get_memory(self, memory_id):
        """One fact or None."""

    @abstractmethod
    def update_memory(self, memory_id, text):
        """Replaces a fact's text. Returns the fact's id afterwards (some services re-create it), or None."""

    @abstractmethod
    def forget(self, memory_id):
        """Deletes one fact. Returns True if it existed."""

    @abstractmethod
    def clear(self):
        """Deletes everything this provider holds for THIS agent (never another agent's data)."""

    # ---- housekeeping ---------------------------------------------------------------------------
    def health(self):
        return True, "ok"

    def close(self):
        """Release resources."""

    @classmethod
    def availability(cls):
        names = cls.import_names or tuple(p.split("[")[0].replace("-", "_") for p in cls.requires)
        missing = [p for p, mod in zip(cls.requires, names) if importlib.util.find_spec(mod) is None]
        if missing:
            return False, f"missing pip package(s): {', '.join(missing)}"
        return True, "ready"


class ComposedMemory:
    """What an agent actually uses: one provider, optionally backed by a fallback for the groups the
    provider does not support. Groups nobody supports degrade to harmless no-ops."""

    def __init__(self, primary, fallback=None):
        self.primary = primary
        self.fallback = fallback
        self.errors = []   # the newest non-fatal problems (capped), shown by `shell:memory status`
        self.failure_count = 0   # total failures ever; compare THIS (not len(errors), which is capped) to detect a failed call

    def _route(self, capability):
        if capability in self.primary.capabilities:
            return self.primary
        if self.fallback is not None and capability in self.fallback.capabilities:
            return self.fallback
        return None

    def supports(self, capability):
        return self._route(capability) is not None

    def _call(self, capability, method, *args, default=None):
        target = self._route(capability)
        if target is None:
            return default
        try:
            return getattr(target, method)(*args)
        except Exception as error:  # a flaky backend must never crash the shell
            self._record_failure(f"{target.name}.{method}: {type(error).__name__}: {error}")
            return default

    def _record_failure(self, message):
        self.failure_count += 1
        self.errors.append(message)
        self.errors[:] = self.errors[-10:]

    # events
    def append_event(self, kind, line):
        return self._call("events", "append_event", kind, line)

    def recent_events(self, count):
        return self._call("events", "recent_events", count, default=[]) or []

    # prompt
    def load_prompt(self):
        return self._call("prompt", "load_prompt", default="") or ""

    def save_prompt(self, text, action):
        """Returns True if it was stored (False when no provider could)."""
        target = self._route("prompt")
        if target is None:
            return False
        before = self.failure_count
        self._call("prompt", "save_prompt", text, action)
        return self.failure_count == before

    def prompt_history(self):
        return self._call("prompt", "prompt_history", default=[]) or []

    # facts
    def remember(self, text, metadata=None):
        return self._call("facts", "remember", text, metadata)

    def recall(self, query, limit=5):
        return self._call("facts", "recall", query, limit, default=[]) or []

    def list_memories(self, limit=50):
        return self._call("facts", "list_memories", limit, default=[]) or []

    def get_memory(self, memory_id):
        return self._call("facts", "get_memory", memory_id)

    def update_memory(self, memory_id, text):
        return self._call("facts", "update_memory", memory_id, text)

    def forget(self, memory_id):
        return bool(self._call("facts", "forget", memory_id, default=False))

    def clear(self):
        for provider in {id(p): p for p in (self.primary, self.fallback) if p is not None}.values():
            try:
                provider.clear()
            except Exception as error:
                self._record_failure(f"{provider.name}.clear: {type(error).__name__}: {error}")

    def health(self):
        ok, message = True, []
        for provider in (self.primary, self.fallback):
            if provider is None:
                continue
            try:
                good, text = provider.health()
            except Exception as error:
                good, text = False, f"{type(error).__name__}: {error}"
            ok = ok and good
            message.append(f"{provider.name}: {text}")
        return ok, "; ".join(message)

    def close(self):
        for provider in (self.primary, self.fallback):
            if provider is not None:
                try:
                    provider.close()
                except Exception:
                    pass

    def describe(self):
        caps = ", ".join(sorted(c for c in ALL_CAPABILITIES if self.supports(c))) or "none"
        text = f"{self.primary.label or self.primary.name} [{self.primary.name}]"
        if self.fallback is not None and self.fallback is not self.primary:
            text += f" + {self.fallback.label or self.fallback.name} [{self.fallback.name}] for what it lacks"
        return f"{text}; supports: {caps}"


class NullMemory(ComposedMemory):
    """No memory configured: every operation is a no-op."""

    def __init__(self):
        self.primary = None
        self.fallback = None
        self.errors = []
        self.failure_count = 0

    def _route(self, capability):
        return None

    def clear(self):
        return None

    def health(self):
        return True, "no memory configured"

    def close(self):
        return None

    def describe(self):
        return "no memory configured"
