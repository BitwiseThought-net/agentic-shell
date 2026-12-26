"""LangGraph store memory (https://docs.langchain.com/oss/python/langgraph/add-memory).

Uses any LangGraph ``BaseStore``. By default an in-process ``InMemoryStore`` (session-only). To use a
persistent store (Postgres, SQLite, Redis, ...) point ``store_factory`` at a callable that returns one:

    "memory": {"provider": "langgraph",
               "options": {"store_factory": "my_package.stores:make_store", "store_options": {"dsn": "..."}}}

Needs: pip install langgraph. Options: store_factory, store_options, semantic (true = pass the query to a store
that has a vector index instead of ranking by keywords).
Isolation: every key lives under the namespace ("agentic_shell", <agent>, <group>).
"""
import datetime
import importlib
import time
import uuid

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord, rank_by_keywords, safe_name

BIG = 10000


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class LangGraphMemory(MemoryProvider):
    name = "langgraph"
    label = "LangGraph store"
    description = "Any LangGraph BaseStore (in-process by default, or your own persistent store)"
    requires = ("langgraph",)

    def setup(self):
        factory = self.options.get("store_factory")
        if factory:
            module, _, attr = str(factory).partition(":")
            self.store = getattr(importlib.import_module(module), attr)(**dict(self.options.get("store_options") or {}))
        else:
            from langgraph.store.memory import InMemoryStore
            self.store = InMemoryStore()
        self.root = ("agentic_shell", safe_name(self.agent))

    def _ns(self, group):
        return self.root + (group,)

    def _items(self, group):
        items = self.store.search(self._ns(group), limit=BIG)
        return sorted(items, key=lambda i: (i.value.get("n", 0), i.key))

    # events
    def append_event(self, kind, line):
        n = time.time_ns()
        self.store.put(self._ns("events"), f"{n:020d}-{uuid.uuid4().hex[:4]}", {"n": n, "kind": kind, "line": line})

    def recent_events(self, count):
        return [i.value["line"] for i in self._items("events") if str(i.value.get("line", "")).startswith("- ")][-count:]

    # prompt
    def load_prompt(self):
        items = self._items("prompt")
        return items[-1].value.get("text", "") if items else ""

    def save_prompt(self, text, action):
        n = time.time_ns()
        self.store.put(self._ns("prompt"), f"{n:020d}-{uuid.uuid4().hex[:4]}", {"n": n, "ts": _now(), "action": action, "text": text})

    def prompt_history(self):
        return [{"ts": i.value.get("ts", ""), "action": i.value.get("action", ""), "text": i.value.get("text", "")}
                for i in self._items("prompt")]

    # facts
    @staticmethod
    def _record(item, score=0.0):
        v = item.value
        return MemoryRecord(id=item.key, text=v.get("text", ""), metadata=dict(v.get("metadata") or {}),
                            created_at=v.get("created_at", ""), score=score)

    def remember(self, text, metadata=None):
        key = uuid.uuid4().hex[:12]
        self.store.put(self._ns("facts"), key, {"n": time.time_ns(), "text": str(text), "metadata": dict(metadata or {}),
                                                "created_at": _now()})
        return key

    def recall(self, query, limit=5):
        if self.options.get("semantic"):
            return [self._record(i, getattr(i, "score", 0.0) or 0.0)
                    for i in self.store.search(self._ns("facts"), query=query, limit=limit)]
        return rank_by_keywords(query, [self._record(i) for i in self._items("facts")], limit)

    def list_memories(self, limit=50):
        return [self._record(i) for i in self._items("facts")][:limit]

    def get_memory(self, memory_id):
        item = self.store.get(self._ns("facts"), memory_id)
        return self._record(item) if item else None

    def update_memory(self, memory_id, text):
        item = self.store.get(self._ns("facts"), memory_id)
        if not item:
            return None
        self.store.put(self._ns("facts"), memory_id, {**item.value, "text": str(text)})
        return memory_id

    def forget(self, memory_id):
        if not self.store.get(self._ns("facts"), memory_id):
            return False
        self.store.delete(self._ns("facts"), memory_id)
        return True

    def clear(self):
        for group in ("events", "prompt", "facts"):
            for item in self.store.search(self._ns(group), limit=BIG):
                self.store.delete(self._ns(group), item.key)
