"""In-process memory: nothing is written anywhere. Lives until `shell:reload` or exit.

Useful for experiments and for agents that should remember within one session only.
"""
import datetime
import uuid

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord, rank_by_keywords


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class RamMemory(MemoryProvider):
    name = "ram"
    label = "RAM memory"
    description = "Session-only memory kept in this process; no files, no dependencies"

    def setup(self):
        self.events = []
        self.prompt = ""
        self.history = []
        self.facts = []

    def append_event(self, kind, line):
        self.events.append(line)

    def recent_events(self, count):
        return [e for e in self.events if e.startswith("- ")][-count:]

    def load_prompt(self):
        return self.prompt

    def save_prompt(self, text, action):
        self.prompt = text
        self.history.append({"ts": _now(), "action": action, "text": text})

    def prompt_history(self):
        return list(self.history)

    def remember(self, text, metadata=None):
        item = {"id": uuid.uuid4().hex[:12], "text": str(text), "metadata": dict(metadata or {}), "created_at": _now()}
        self.facts.append(item)
        return item["id"]

    @staticmethod
    def _record(d):
        return MemoryRecord(id=d["id"], text=d["text"], metadata=dict(d["metadata"]), created_at=d["created_at"])

    def recall(self, query, limit=5):
        return rank_by_keywords(query, [self._record(d) for d in self.facts], limit)

    def list_memories(self, limit=50):
        return [self._record(d) for d in self.facts][:limit]

    def get_memory(self, memory_id):
        return next((self._record(d) for d in self.facts if d["id"] == memory_id), None)

    def update_memory(self, memory_id, text):
        for d in self.facts:
            if d["id"] == memory_id:
                d["text"] = str(text)
                return memory_id
        return None

    def forget(self, memory_id):
        kept = [d for d in self.facts if d["id"] != memory_id]
        changed = len(kept) != len(self.facts)
        self.facts = kept
        return changed

    def clear(self):
        self.setup()
