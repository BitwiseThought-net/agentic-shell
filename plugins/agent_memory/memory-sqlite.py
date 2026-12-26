"""SQLite memory: one database file for every agent, rows keyed by agent name. Standard library only.

Options: {"path": "memory/agent_memory.sqlite3"}   (relative to the folder holding agents.json)
Recall uses simple keyword matching (no embeddings).
"""
import datetime
import json
import os
import sqlite3
import uuid

from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord, rank_by_keywords

SCHEMA = """
CREATE TABLE IF NOT EXISTS events  (n INTEGER PRIMARY KEY AUTOINCREMENT, agent TEXT NOT NULL, kind TEXT, line TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS prompts (n INTEGER PRIMARY KEY AUTOINCREMENT, agent TEXT NOT NULL, ts TEXT, action TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS facts   (n INTEGER PRIMARY KEY AUTOINCREMENT, agent TEXT NOT NULL, id TEXT NOT NULL,
                                    text TEXT, metadata TEXT, created_at TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS i_events  ON events(agent);
CREATE INDEX IF NOT EXISTS i_prompts ON prompts(agent);
CREATE INDEX IF NOT EXISTS i_facts   ON facts(agent, id);
"""


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


class SqliteMemory(MemoryProvider):
    name = "sqlite"
    label = "SQLite memory"
    description = "Single SQLite database shared by all agents (rows isolated by agent); no dependencies"

    def setup(self):
        default = os.path.join(self.context.default_dir, "agent_memory.sqlite3")
        self.path = self.context.resolve(self.options.get("path") or default)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)

    def _db(self):
        class _Conn:
            def __enter__(inner):
                inner.c = sqlite3.connect(self.path, timeout=10)
                return inner.c

            def __exit__(inner, exc_type, exc, tb):
                try:
                    (inner.c.rollback if exc_type else inner.c.commit)()
                finally:
                    inner.c.close()
        return _Conn()

    def append_event(self, kind, line):
        with self._db() as db:
            db.execute("INSERT INTO events(agent, kind, line) VALUES (?,?,?)", (self.agent, kind, line))

    def recent_events(self, count):
        with self._db() as db:
            rows = db.execute("SELECT line FROM events WHERE agent=? AND line LIKE '- %' ORDER BY n DESC LIMIT ?",
                              (self.agent, int(count))).fetchall()
        return [r[0] for r in reversed(rows)]

    def load_prompt(self):
        with self._db() as db:
            row = db.execute("SELECT text FROM prompts WHERE agent=? ORDER BY n DESC LIMIT 1", (self.agent,)).fetchone()
        return row[0] if row and row[0] else ""

    def save_prompt(self, text, action):
        with self._db() as db:
            db.execute("INSERT INTO prompts(agent, ts, action, text) VALUES (?,?,?,?)", (self.agent, _now(), action, text))

    def prompt_history(self):
        with self._db() as db:
            rows = db.execute("SELECT ts, action, text FROM prompts WHERE agent=? ORDER BY n", (self.agent,)).fetchall()
        return [{"ts": r[0], "action": r[1], "text": r[2]} for r in rows]

    @staticmethod
    def _record(row):
        return MemoryRecord(id=row[0], text=row[1], metadata=json.loads(row[2] or "{}"), created_at=row[3] or "")

    def _all(self):
        with self._db() as db:
            rows = db.execute("SELECT id, text, metadata, created_at FROM facts WHERE agent=? ORDER BY n", (self.agent,)).fetchall()
        return [self._record(r) for r in rows]

    def remember(self, text, metadata=None):
        memory_id = uuid.uuid4().hex[:12]
        with self._db() as db:
            db.execute("INSERT INTO facts(agent, id, text, metadata, created_at, updated_at) VALUES (?,?,?,?,?,?)",
                       (self.agent, memory_id, str(text), json.dumps(dict(metadata or {})), _now(), _now()))
        return memory_id

    def recall(self, query, limit=5):
        return rank_by_keywords(query, self._all(), limit)

    def list_memories(self, limit=50):
        return self._all()[:limit]

    def get_memory(self, memory_id):
        return next((r for r in self._all() if r.id == memory_id), None)

    def update_memory(self, memory_id, text):
        with self._db() as db:
            cur = db.execute("UPDATE facts SET text=?, updated_at=? WHERE agent=? AND id=?", (str(text), _now(), self.agent, memory_id))
        return memory_id if cur.rowcount else None

    def forget(self, memory_id):
        with self._db() as db:
            cur = db.execute("DELETE FROM facts WHERE agent=? AND id=?", (self.agent, memory_id))
        return cur.rowcount > 0

    def clear(self):
        with self._db() as db:
            for table in ("events", "prompts", "facts"):
                db.execute(f"DELETE FROM {table} WHERE agent=?", (self.agent,))

    def health(self):
        try:
            with self._db() as db:
                db.execute("SELECT 1")
            return True, f"database: {self.path}"
        except sqlite3.Error as error:
            return False, str(error)
