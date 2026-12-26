"""Behavioural contract every storage-backed memory provider must satisfy, run against each of them.

The same checks run for file, sqlite, ram and (when installed) LangGraph, so a new provider can be verified
by adding its name to PROVIDERS. Two agents are always created on the SAME backend to prove isolation."""
import importlib.util
import json
import os
import sqlite3

import pytest

from agentic_shell import agent_memory as memory_factory
from agentic_shell.agent_memory.base import MemoryContext

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None
PROVIDERS = ["file", "ram", "sqlite",
             pytest.param("langgraph", marks=pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph is not installed"))]
SHARED = {"file", "sqlite", "langgraph"}   # backends that two instances can share (ram is per instance)


@pytest.fixture(autouse=True)
def fresh_shared_store():
    import shared_store
    shared_store.reset()
    yield
    shared_store.reset()


@pytest.fixture
def make(tmp_path):
    memory_factory.registry.ensure_discovered()

    def _make(kind, agent="dev", **options):
        base = {"file": {"dir": str(tmp_path / "mem")}, "sqlite": {"path": str(tmp_path / "mem.db")},
                "ram": {}, "langgraph": {"store_factory": "shared_store:get_store"}}[kind]
        cls = memory_factory.registry.providers[kind]
        return cls(agent, {**base, **options}, MemoryContext(base_dir=str(tmp_path), default_dir=str(tmp_path / "mem")))
    return _make


@pytest.mark.parametrize("kind", PROVIDERS)
class TestContract:
    def test_declares_everything_it_implements(self, make, kind):
        provider = make(kind)
        assert provider.capabilities == {"events", "prompt", "facts"} and provider.health()[0] is True
        provider.close()

    # ---- events
    def test_recent_events_returns_the_newest_log_lines_in_order(self, make, kind):
        mem = make(kind)
        assert mem.recent_events(5) == []
        for i in range(7):
            mem.append_event("tool", f"- entry {i}")
        mem.append_event("note", "not a list item")   # only "- " lines count as entries
        assert mem.recent_events(3) == ["- entry 4", "- entry 5", "- entry 6"]
        assert mem.recent_events(50)[0] == "- entry 0" and len(mem.recent_events(50)) == 7

    # ---- prompt
    def test_prompt_roundtrip_history_and_reset(self, make, kind):
        mem = make(kind)
        assert mem.load_prompt() == "" and mem.prompt_history() == []
        mem.save_prompt("first", "update")
        mem.save_prompt("second", "update")
        assert mem.load_prompt() == "second"
        history = mem.prompt_history()
        assert [h["text"] for h in history] == ["first", "second"] and [h["action"] for h in history] == ["update", "update"]
        assert all(h["ts"] for h in history)
        mem.save_prompt("", "reset")
        assert mem.load_prompt() == "" and [h["action"] for h in mem.prompt_history()] == ["update", "update", "reset"]

    def test_unicode_and_quotes_survive(self, make, kind):
        mem = make(kind)
        text = "Préfère les diffs « courts » — ✓ 'x' \"y\" \n second line"
        mem.save_prompt(text, "update")
        fact_id = mem.remember(text)
        assert mem.load_prompt() == text and mem.get_memory(fact_id).text == text

    # ---- facts
    def test_fact_lifecycle(self, make, kind):
        mem = make(kind)
        first = mem.remember("the staging server is called atlas", {"source": "user", "n": 1})
        second = mem.remember("deploys happen on fridays")
        assert first != second and [r.id for r in mem.list_memories()] == [first, second]
        got = mem.get_memory(first)
        assert got.text == "the staging server is called atlas" and got.metadata == {"source": "user", "n": 1}
        assert mem.update_memory(first, "the staging server is called hermes") == first
        assert mem.get_memory(first).text == "the staging server is called hermes"
        assert mem.update_memory("does-not-exist", "x") is None
        assert mem.get_memory("does-not-exist") is None
        assert mem.forget(second) is True and mem.forget(second) is False
        assert [r.id for r in mem.list_memories()] == [first]

    def test_recall_ranks_by_relevance_and_honours_limit(self, make, kind):
        mem = make(kind)
        mem.remember("python is used for the build scripts")
        best = mem.remember("python and pytest run the python test suite")
        mem.remember("the office plants need water")
        found = mem.recall("python tests", limit=5)
        assert found and found[0].id == best and all("plants" not in r.text for r in found)
        assert len(mem.recall("python", limit=1)) == 1
        assert mem.recall("zebra") == []

    def test_list_limit(self, make, kind):
        mem = make(kind)
        for i in range(5):
            mem.remember(f"fact {i}")
        assert len(mem.list_memories(3)) == 3

    # ---- clear
    def test_clear_wipes_every_group(self, make, kind):
        mem = make(kind)
        mem.append_event("tool", "- x")
        mem.save_prompt("p", "update")
        mem.remember("f")
        mem.clear()
        assert mem.recent_events(5) == [] and mem.load_prompt() == "" and mem.prompt_history() == [] and mem.list_memories() == []


@pytest.mark.parametrize("kind", sorted(SHARED & {"file", "sqlite", "langgraph"}) if HAS_LANGGRAPH else ["file", "sqlite"])
class TestIsolationOnASharedBackend:
    """Two agents on the same files / database / store must never see or touch each other's data."""

    def test_nothing_leaks_between_agents(self, make, kind):
        alpha, beta = make(kind, "alpha"), make(kind, "beta")
        alpha.append_event("tool", "- alpha ran something")
        alpha.save_prompt("alpha secret refinement", "update")
        alpha_fact = alpha.remember("alpha's private fact about atlas")
        assert beta.recent_events(10) == [] and beta.load_prompt() == "" and beta.prompt_history() == []
        assert beta.list_memories() == [] and beta.recall("atlas") == []
        # ...and cannot reach alpha's fact by guessing its id
        assert beta.get_memory(alpha_fact) is None
        assert beta.update_memory(alpha_fact, "overwritten by beta") is None
        assert beta.forget(alpha_fact) is False
        assert alpha.get_memory(alpha_fact).text == "alpha's private fact about atlas"

    def test_clear_only_affects_its_own_agent(self, make, kind):
        alpha, beta = make(kind, "alpha"), make(kind, "beta")
        for mem, tag in ((alpha, "a"), (beta, "b")):
            mem.append_event("tool", f"- {tag}")
            mem.save_prompt(f"prompt {tag}", "update")
            mem.remember(f"fact {tag}")
        alpha.clear()
        assert alpha.list_memories() == [] and alpha.load_prompt() == ""
        assert beta.load_prompt() == "prompt b" and [r.text for r in beta.list_memories()] == ["fact b"]
        assert beta.recent_events(5) == ["- b"]

    @pytest.mark.parametrize("names", [("a/b", "a_b"), ("..", "..."), ("A", "a"), ("x'; DROP TABLE facts;--", "x")])
    def test_distinct_names_never_collide(self, make, kind, names):
        first, second = make(kind, names[0]), make(kind, names[1])
        first.remember("only first")
        first.save_prompt("only first", "update")
        assert second.list_memories() == [] and second.load_prompt() == ""
        assert [r.text for r in first.list_memories()] == ["only first"]


@pytest.mark.parametrize("kind", ["file", "sqlite"])
class TestPersistence:
    def test_a_new_instance_sees_what_the_old_one_stored(self, make, kind):
        old = make(kind)
        old.append_event("tool", "- persisted")
        old.save_prompt("kept", "update")
        fact = old.remember("kept fact")
        old.close()
        new = make(kind)
        assert new.recent_events(5) == ["- persisted"] and new.load_prompt() == "kept"
        assert new.get_memory(fact).text == "kept fact"


class TestFileProviderDetails:
    def test_layout_is_unchanged_from_earlier_versions(self, make, tmp_path):
        mem = make("file")
        mem.append_event("tool", "- line")
        mem.save_prompt("tip", "update")
        mem.remember("fact")
        base = tmp_path / "mem"
        assert (base / "agent_log" / "dev.md").read_text().startswith("# Action log for @dev")
        assert json.loads((base / "agent_prompts" / "dev.json").read_text())["refinements"] == "tip"
        assert json.loads((base / "agent_memories" / "dev.json").read_text())[0]["text"] == "fact"

    def test_log_header_is_written_once(self, make, tmp_path):
        mem = make("file")
        mem.append_event("a", "- 1")
        mem.append_event("a", "- 2")
        assert (tmp_path / "mem" / "agent_log" / "dev.md").read_text().count("# Action log") == 1

    @pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"refinements": 5}', '{"history": "x"}', ""])
    def test_corrupt_prompt_file_is_tolerated(self, make, tmp_path, content):
        mem = make("file")
        os.makedirs(tmp_path / "mem" / "agent_prompts")
        (tmp_path / "mem" / "agent_prompts" / "dev.json").write_text(content)
        assert mem.load_prompt() == "" and isinstance(mem.prompt_history(), list)
        mem.save_prompt("fresh", "update")
        assert mem.load_prompt() == "fresh"

    @pytest.mark.parametrize("content", ["not json", '{"a": 1}', '[1, "x", {"id": "k", "text": "ok"}]'])
    def test_corrupt_facts_file_is_tolerated(self, make, tmp_path, content):
        mem = make("file")
        os.makedirs(tmp_path / "mem" / "agent_memories")
        (tmp_path / "mem" / "agent_memories" / "dev.json").write_text(content)
        assert isinstance(mem.list_memories(), list)
        mem.remember("new")
        assert "new" in [r.text for r in mem.list_memories()]

    def test_writes_are_atomic_no_temp_files_left(self, make, tmp_path):
        mem = make("file")
        for i in range(5):
            mem.remember(f"f{i}")
            mem.save_prompt(f"p{i}", "update")
        leftovers = [f for _, _, files in os.walk(tmp_path / "mem") for f in files if f.endswith(".tmp")]
        assert leftovers == []

    def test_an_unwritable_folder_raises_for_the_composer_to_handle(self, make, tmp_path):
        mem = make("file")
        (tmp_path / "mem").write_text("i am a file, not a folder")
        with pytest.raises(OSError):
            mem.append_event("tool", "- x")
        ok, message = mem.health()
        assert ok is False and "cannot create" in message

    def test_clear_when_nothing_exists_is_fine(self, make):
        make("file").clear()

    def test_default_folder_comes_from_the_context(self, tmp_path):
        memory_factory.registry.ensure_discovered()
        cls = memory_factory.registry.providers["file"]
        mem = cls("dev", {}, MemoryContext(base_dir=str(tmp_path), default_dir=str(tmp_path / "ctx")))
        mem.remember("x")
        assert (tmp_path / "ctx" / "agent_memories" / "dev.json").exists()


class TestSqliteProviderDetails:
    def test_default_path_and_schema(self, tmp_path):
        memory_factory.registry.ensure_discovered()
        cls = memory_factory.registry.providers["sqlite"]
        mem = cls("dev", {}, MemoryContext(base_dir=str(tmp_path), default_dir=str(tmp_path / "ctx")))
        assert mem.path == str(tmp_path / "ctx" / "agent_memory.sqlite3")
        tables = {r[0] for r in sqlite3.connect(mem.path).execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"events", "prompts", "facts"} <= tables

    def test_injection_attempts_in_text_are_just_text(self, make):
        mem = make("sqlite")
        evil = "'); DROP TABLE facts; --"
        fact = mem.remember(evil)
        mem.append_event("tool", f"- {evil}")
        assert mem.get_memory(fact).text == evil and mem.recent_events(1) == [f"- {evil}"]
        assert mem.recall("DROP TABLE") and len(mem.list_memories()) == 1

    def test_failed_transaction_rolls_back_and_health_reports_trouble(self, make, tmp_path):
        mem = make("sqlite")
        with pytest.raises(sqlite3.Error):
            with mem._db() as db:
                db.execute("INSERT INTO facts(agent, id) VALUES ('dev', 'x')")
                db.execute("INSERT INTO nosuchtable VALUES (1)")
        assert mem.list_memories() == []                      # the half-done insert was rolled back
        os.remove(mem.path)
        os.mkdir(mem.path)                                    # a directory where the database file should be
        ok, message = mem.health()
        assert ok is False and message


class TestRamProvider:
    def test_session_only_and_recent_filter(self, make):
        mem = make("ram")
        mem.append_event("x", "not an entry")
        assert mem.recent_events(5) == []
        mem.remember("a")
        mem.clear()
        assert mem.list_memories() == []


@pytest.mark.skipif(not HAS_LANGGRAPH, reason="langgraph is not installed")
class TestLangGraphProviderDetails:
    def test_default_store_is_private_to_the_instance(self, tmp_path):
        memory_factory.registry.ensure_discovered()
        cls = memory_factory.registry.providers["langgraph"]
        context = MemoryContext(base_dir=str(tmp_path))
        one, two = cls("dev", {}, context), cls("dev", {}, context)
        one.remember("x")
        assert two.list_memories() == []

    def test_namespace_is_per_agent_inside_one_store(self, make):
        mem = make("langgraph", "dev")
        mem.remember("x")
        keys = [n for n in mem.store.list_namespaces()]
        assert all(ns[:2] == ("agentic_shell", "dev") for ns in keys) and keys

    def test_semantic_option_uses_the_stores_own_search(self, make):
        mem = make("langgraph", semantic=True)
        mem.remember("semantic hit")
        assert [r.text for r in mem.recall("whatever", 5)] == ["semantic hit"]

    def test_bad_store_factory_is_reported_by_the_factory(self, tmp_path):
        with pytest.raises(memory_factory.MemoryUnavailable, match="failed to start"):
            memory_factory.build({"provider": "langgraph", "options": {"store_factory": "no.such.module:thing"}}, "dev", str(tmp_path))
