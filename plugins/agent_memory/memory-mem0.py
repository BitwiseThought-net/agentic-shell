"""Mem0 memory (https://docs.mem0.ai) for agent facts: self-hosted ``Memory`` or the hosted platform.

Needs: pip install mem0ai.   Options:
    {"api_key_env": "MEM0_API_KEY"}   use the hosted platform (MemoryClient) with that key
    {"config": {...}}                  self-hosted Memory.from_config(config) (vector store, embedder, LLM...)
    (neither)                          self-hosted Memory() with Mem0's defaults
Facts are stored verbatim (``infer=False``) so prompts are never paraphrased by an LLM.
Only the ``facts`` group is provided; the action log and prompt go to the ``fallback`` provider (default file).
Isolation: every call is scoped by user_id = "agentic-shell:<agent>" and checked again on get/update/delete.
"""
import inspect
import os

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord


class Mem0Memory(MemoryProvider):
    name = "mem0"
    label = "Mem0"
    description = "Mem0 self-hosted or platform memory (facts only; log/prompt use the fallback)"
    requires = ("mem0ai",)
    import_names = ("mem0",)
    capabilities = frozenset({"facts"})

    def setup(self):
        self.ns = f"agentic-shell:{self.agent}"
        key_env = self.options.get("api_key_env")
        if key_env:
            from mem0 import MemoryClient
            self.client = MemoryClient(api_key=os.environ.get(str(key_env), ""))
        else:
            from mem0 import Memory
            config = self.options.get("config")
            self.client = Memory.from_config(config) if config else Memory()

    # -- helpers
    @staticmethod
    def _items(result):
        items = result.get("results", []) if isinstance(result, dict) else (result or [])
        return [i for i in items if isinstance(i, dict)]

    def _record(self, item):
        return MemoryRecord(id=str(item.get("id", "")), text=str(item.get("memory") or item.get("text") or item.get("data") or ""),
                            metadata={k: v for k, v in (item.get("metadata") or {}).items() if k != "agentic_namespace"},
                            score=float(item.get("score") or 0.0), created_at=str(item.get("created_at") or ""))

    def _owned(self, item):
        if not isinstance(item, dict):
            return False
        return item.get("user_id") == self.ns or (item.get("metadata") or {}).get("agentic_namespace") == self.ns

    def remember(self, text, metadata=None):
        meta = {**dict(metadata or {}), "agentic_namespace": self.ns}
        result = self.client.add(str(text), user_id=self.ns, agent_id=self.agent, metadata=meta, infer=False)
        items = self._items(result)
        return str(items[0].get("id", "")) if items else ""

    def recall(self, query, limit=5):
        result = self.client.search(query, filters={"user_id": self.ns}, top_k=limit)
        return [self._record(i) for i in self._items(result)][:limit]

    def list_memories(self, limit=50):
        result = self.client.get_all(filters={"user_id": self.ns}, top_k=limit)
        return [self._record(i) for i in self._items(result)][:limit]

    def get_memory(self, memory_id):
        item = self.client.get(memory_id)
        return self._record(item) if self._owned(item) else None

    def update_memory(self, memory_id, text):
        if not self._owned(self.client.get(memory_id)):
            return None
        self.client.update(memory_id, text=str(text))
        return memory_id

    def forget(self, memory_id):
        if not self._owned(self.client.get(memory_id)):
            return False
        self.client.delete(memory_id)
        return True

    def clear(self):
        params = inspect.signature(self.client.delete_all).parameters
        if "user_id" in params:
            self.client.delete_all(user_id=self.ns)
        else:
            self.client.delete_all(filters={"user_id": self.ns})
