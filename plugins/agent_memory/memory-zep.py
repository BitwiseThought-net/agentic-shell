"""Zep memory (https://help.getzep.com): each agent gets its own Zep knowledge graph; facts are stored as
episodes and recalled with Zep's episode search.

Needs: pip install zep-cloud.   Options: {"api_key_env": "ZEP_API_KEY", "base_url": "<optional self-hosted URL>"}
Tested against zep-cloud 4.2 (graph.create/list, graph.episode.add/list/get/delete, graph.search_episodes).
Zep builds its graph asynchronously, so a fresh fact may take a moment to become searchable. Episodes are
immutable: ``update_memory`` deletes and re-adds, so the id changes. Only the ``facts`` group is provided.
"""
import os

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord


class ZepMemory(MemoryProvider):
    name = "zep"
    label = "Zep"
    description = "Zep knowledge-graph memory, one graph per agent (facts only; log/prompt use the fallback)"
    requires = ("zep-cloud",)
    import_names = ("zep_cloud",)
    capabilities = frozenset({"facts"})

    def setup(self):
        from zep_cloud.client import Zep
        kwargs = {"api_key": os.environ.get(str(self.options.get("api_key_env") or "ZEP_API_KEY"), "")}
        if self.options.get("base_url"):
            kwargs["base_url"] = str(self.options["base_url"])
        self.client = Zep(**kwargs)
        self.graph_name = f"agentic-shell:{self.agent}"
        self._gid = None

    def _graph(self):
        if self._gid is None:
            for graph in self.client.graph.list(search=self.graph_name, page_size=50):
                if getattr(graph, "name", None) == self.graph_name:
                    self._gid = graph.uuid_
                    break
            else:
                self._gid = self.client.graph.create(name=self.graph_name, description="agentic-shell agent memory").uuid_
        return self._gid

    @staticmethod
    def _record(ep):
        return MemoryRecord(id=str(getattr(ep, "uuid_", "") or ""), text=str(getattr(ep, "content", "") or ""),
                            metadata=dict(getattr(ep, "metadata", None) or {}), score=float(getattr(ep, "score", 0) or 0),
                            created_at=str(getattr(ep, "created_at", "") or ""))

    @staticmethod
    def _take(pager, limit):
        out = []
        for item in pager:
            out.append(item)
            if len(out) >= limit:
                break
        return out

    def remember(self, text, metadata=None):
        result = self.client.graph.episode.add(self._graph(), data=str(text), type="text",
                                               metadata=dict(metadata or {}), source_description="agentic-shell memory")
        return str(getattr(getattr(result, "episode", None), "uuid_", "") or "")

    def recall(self, query, limit=5):
        pager = self.client.graph.search_episodes(self._graph(), query=query, page_size=limit)
        return [self._record(e) for e in self._take(pager, limit)]

    def list_memories(self, limit=50):
        pager = self.client.graph.episode.list(self._graph(), page_size=min(limit, 100), order_by="created_at", order="asc")
        return [self._record(e) for e in self._take(pager, limit)]

    def get_memory(self, memory_id):
        try:
            return self._record(self.client.graph.episode.get(self._graph(), memory_id))
        except Exception:
            return None

    def update_memory(self, memory_id, text):
        current = self.get_memory(memory_id)
        if current is None:
            return None
        self.forget(memory_id)
        return self.remember(text, current.metadata)

    def forget(self, memory_id):
        if self.get_memory(memory_id) is None:
            return False
        self.client.graph.episode.delete(self._graph(), memory_id)
        return True

    def clear(self):
        if self._gid is None:
            for graph in self.client.graph.list(search=self.graph_name, page_size=50):
                if getattr(graph, "name", None) == self.graph_name:
                    self._gid = graph.uuid_
        if self._gid is not None:
            self.client.graph.delete(self._gid)
            self._gid = None

    def health(self):
        try:
            self._take(self.client.graph.list(page_size=1), 1)
            return True, "Zep reachable"
        except Exception as error:
            return False, f"{type(error).__name__}: {error}"
