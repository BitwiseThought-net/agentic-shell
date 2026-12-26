"""Cognee memory (https://www.cognee.ai): facts are ingested into a per-agent dataset and recalled with
Cognee's chunk search.

Needs: pip install cognee, plus the LLM/embedding keys Cognee itself requires (see its docs) because
``cognify`` builds the index. Options: {"cognify": true}  (set false to add without indexing).
Tested against cognee 1.6 (add, cognify, search, forget are async; used through asyncio.run).
EXPERIMENTAL: Cognee does not give per-item ids or text back through its public calls, so this provider can
``remember``, ``recall`` and ``clear`` but not list, get, update or forget single items. Only ``facts`` is provided.
"""
import asyncio
import re
import uuid

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord

_MARK = re.compile(r"\n\n\[agentic-shell-id: ([0-9a-f]+)\]\s*$")


class CogneeMemory(MemoryProvider):
    name = "cognee"
    label = "Cognee"
    description = "Cognee knowledge-graph memory, one dataset per agent (experimental; facts only)"
    requires = ("cognee",)
    capabilities = frozenset({"facts"})

    def setup(self):
        import cognee
        self.cognee = cognee
        self.dataset = f"agentic-shell-{self.agent}"
        self.do_cognify = self.options.get("cognify", True) is not False

    @staticmethod
    def _run(coro):
        return asyncio.run(coro)

    def remember(self, text, metadata=None):
        memory_id = uuid.uuid4().hex[:12]
        self._run(self.cognee.add(f"{text}\n\n[agentic-shell-id: {memory_id}]", dataset_name=self.dataset))
        if self.do_cognify:
            self._run(self.cognee.cognify(datasets=[self.dataset]))
        return memory_id

    def recall(self, query, limit=5):
        from cognee import SearchType
        hits = self._run(self.cognee.search(query_text=query, query_type=SearchType.CHUNKS,
                                            datasets=[self.dataset], top_k=limit)) or []
        out = []
        for hit in hits[:limit]:
            raw = hit.get("text") if isinstance(hit, dict) else str(hit)
            raw = str(raw or "")
            marker = _MARK.search(raw)
            out.append(MemoryRecord(id=marker.group(1) if marker else "", text=_MARK.sub("", raw)))
        return out

    def list_memories(self, limit=50):
        raise NotImplementedError("Cognee cannot list stored items; use recall")

    def get_memory(self, memory_id):
        raise NotImplementedError("Cognee cannot fetch a single item; use recall")

    def update_memory(self, memory_id, text):
        raise NotImplementedError("Cognee cannot update a single item")

    def forget(self, memory_id):
        raise NotImplementedError("Cognee cannot forget a single item; use clear")

    def clear(self):
        self._run(self.cognee.forget(dataset=self.dataset))
