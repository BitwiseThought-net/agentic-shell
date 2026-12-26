"""File-based memory: plain files you can read, diff and back up. The default provider.

Layout under the memory folder (identical to earlier versions, so existing memory keeps working):
    agent_log/<agent>.md           action log (append-only Markdown list)
    agent_prompts/<agent>.json     {"refinements": "...", "history": [...]}   (the agent's own prompt)
    agent_memories/<agent>.json    facts: [{"id", "text", "metadata", "created_at", "updated_at"}]
Options: {"dir": "memory"}   (relative to the folder holding agents.json; default AGENT_MEMORY_DIR)
Every file name embeds the agent name, so agents never share data.
"""
import datetime
import json
import os
import uuid

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord, rank_by_keywords, safe_name


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class FileMemory(MemoryProvider):
    name = "file"
    label = "File memory"
    description = "Markdown action log + JSON prompt/facts files; no dependencies"

    def setup(self):
        folder = self.options.get("dir") or self.context.default_dir
        self.dir = self.context.resolve(folder)
        stem = safe_name(self.agent)
        self.log_path = os.path.join(self.dir, "agent_log", f"{stem}.md")
        self.prompt_path = os.path.join(self.dir, "agent_prompts", f"{stem}.json")
        self.facts_path = os.path.join(self.dir, "agent_memories", f"{stem}.json")

    # ---- helpers
    @staticmethod
    def _write_json(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{uuid.uuid4().hex[:6]}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)

    @staticmethod
    def _read_json(path, default):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return default

    # ---- events
    def append_event(self, kind, line):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        is_new = not os.path.exists(self.log_path)
        with open(self.log_path, "a", encoding="utf-8") as f:
            if is_new:
                f.write(f"# Action log for @{self.agent}\n\n"
                        "Append-only, written by shell.py. Command output is deliberately NOT recorded.\n\n")
            f.write(line + "\n")

    def recent_events(self, count):
        try:
            with open(self.log_path, "r", encoding="utf-8") as f:
                entries = [ln.rstrip("\n") for ln in f if ln.startswith("- ")]
        except OSError:
            return []
        return entries[-count:]

    # ---- prompt
    def _prompt_data(self):
        data = self._read_json(self.prompt_path, {})
        return data if isinstance(data, dict) else {}

    def load_prompt(self):
        text = self._prompt_data().get("refinements", "")
        return text if isinstance(text, str) else ""

    def prompt_history(self):
        history = self._prompt_data().get("history", [])
        return history if isinstance(history, list) else []

    def save_prompt(self, text, action):
        history = self.prompt_history()
        history.append({"ts": _now(), "action": action, "text": text})
        self._write_json(self.prompt_path, {"refinements": text, "history": history})

    # ---- facts
    def _facts(self):
        data = self._read_json(self.facts_path, [])
        return [d for d in data if isinstance(d, dict) and "id" in d] if isinstance(data, list) else []

    @staticmethod
    def _record(d):
        return MemoryRecord(id=d["id"], text=d.get("text", ""), metadata=d.get("metadata") or {},
                            created_at=d.get("created_at", ""))

    def remember(self, text, metadata=None):
        facts = self._facts()
        item = {"id": uuid.uuid4().hex[:12], "text": str(text), "metadata": dict(metadata or {}),
                "created_at": _now(), "updated_at": _now()}
        facts.append(item)
        self._write_json(self.facts_path, facts)
        return item["id"]

    def recall(self, query, limit=5):
        return rank_by_keywords(query, [self._record(d) for d in self._facts()], limit)

    def list_memories(self, limit=50):
        return [self._record(d) for d in self._facts()][:limit]

    def get_memory(self, memory_id):
        return next((self._record(d) for d in self._facts() if d["id"] == memory_id), None)

    def update_memory(self, memory_id, text):
        facts = self._facts()
        for d in facts:
            if d["id"] == memory_id:
                d["text"], d["updated_at"] = str(text), _now()
                self._write_json(self.facts_path, facts)
                return memory_id
        return None

    def forget(self, memory_id):
        facts = self._facts()
        kept = [d for d in facts if d["id"] != memory_id]
        if len(kept) == len(facts):
            return False
        self._write_json(self.facts_path, kept)
        return True

    def clear(self):
        for path in (self.log_path, self.prompt_path, self.facts_path):
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    def health(self):
        try:
            os.makedirs(self.dir, exist_ok=True)
            return True, f"writable: {self.dir}"
        except OSError as error:
            return False, f"cannot create {self.dir}: {error}"
