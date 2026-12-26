"""Letta (MemGPT) memory (https://www.letta.com): each agent gets its own Letta agent and its facts are kept in
that agent's archival memory (passages).

Needs: pip install letta-client.   Options:
    {"base_url": "http://localhost:8283", "api_key_env": "LETTA_API_KEY",   # self-hosted server or Letta Cloud
     "model": "<llm handle>", "embedding": "<embedding handle>"}            # required the first time (to create the agent)
Tested against letta-client 1.12 (agents.list/create/delete, agents.passages.create/search/list/delete).
Passages are immutable: ``update_memory`` deletes and re-creates, so the id changes. Only ``facts`` is provided.
"""
import os

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord


class LettaMemory(MemoryProvider):
    name = "letta"
    label = "Letta"
    description = "Letta archival memory, one Letta agent per shell agent (facts only; log/prompt use the fallback)"
    requires = ("letta-client",)
    import_names = ("letta_client",)
    capabilities = frozenset({"facts"})

    def setup(self):
        from letta_client import Letta
        kwargs = {"base_url": str(self.options.get("base_url") or os.environ.get("LETTA_BASE_URL") or "http://localhost:8283")}
        key = os.environ.get(str(self.options.get("api_key_env") or "LETTA_API_KEY"), "")
        if key:
            kwargs["api_key"] = key
        self.client = Letta(**kwargs)
        self.letta_name = f"agentic-shell:{self.agent}"
        self._aid = None

    def _agent(self, create=True):
        if self._aid is None:
            page = self.client.agents.list(name=self.letta_name, limit=5)
            items = getattr(page, "items", None)
            if items is None:          # a bare iterable page rather than one exposing .items
                items = list(page)
            found = [a for a in items if getattr(a, "name", None) == self.letta_name]
            if found:
                self._aid = found[0].id
            elif create:
                model, embedding = self.options.get("model"), self.options.get("embedding")
                if not model or not embedding:
                    raise ValueError("Letta needs options.model and options.embedding to create this agent's Letta agent")
                self._aid = self.client.agents.create(name=self.letta_name, model=model, embedding=embedding,
                                                      memory_blocks=[]).id
        return self._aid

    @staticmethod
    def _record(p, score=0.0):
        text = getattr(p, "text", None) or getattr(p, "content", None) or ""
        return MemoryRecord(id=str(getattr(p, "id", "") or ""), text=str(text), metadata={},
                            score=score, created_at=str(getattr(p, "created_at", "") or ""))

    def remember(self, text, metadata=None):
        created = self.client.agents.passages.create(self._agent(), text=str(text), tags=["agentic-shell"])
        return str(getattr(created[0], "id", "")) if created else ""

    def recall(self, query, limit=5):
        response = self.client.agents.passages.search(self._agent(), query=query, top_k=limit)
        return [self._record(r) for r in (response.results or [])][:limit]

    def list_memories(self, limit=50):
        return [self._record(p) for p in self.client.agents.passages.list(self._agent(), limit=limit)][:limit]

    def get_memory(self, memory_id):
        return next((r for r in self.list_memories(1000) if r.id == memory_id), None)

    def update_memory(self, memory_id, text):
        if self.get_memory(memory_id) is None:
            return None
        self.forget(memory_id)
        return self.remember(text)

    def forget(self, memory_id):
        if self.get_memory(memory_id) is None:
            return False
        self.client.agents.passages.delete(memory_id, agent_id=self._agent())
        return True

    def clear(self):
        aid = self._agent(create=False)
        if aid:
            self.client.agents.delete(aid)
            self._aid = None
