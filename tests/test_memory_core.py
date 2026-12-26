"""Memory factory, composition (provider + fallback), the no-op memory, and the shared helpers."""
import os

import pytest

from agentic_shell import agent_memory as memory_factory
from agentic_shell.agent_memory.base import (ComposedMemory, MemoryContext, MemoryProvider, MemoryRecord, NullMemory,
                                       rank_by_keywords, safe_name)
from test_plugins import MEMORY_PLUGIN, write_plugin


class Boom(MemoryProvider):
    """Fails on request; used to prove one flaky backend can never crash the shell."""
    name = "boom"
    label = "Boom"
    flaky = True

    def setup(self):
        self.data = {}

    def append_event(self, kind, line):
        raise OSError("log failed")

    def recent_events(self, count):
        raise OSError("read failed")

    def load_prompt(self):
        raise OSError("prompt read failed")

    def save_prompt(self, text, action):
        raise OSError("prompt write failed")

    def prompt_history(self):
        raise OSError("history failed")

    def remember(self, text, metadata=None):
        raise OSError("remember failed")

    def recall(self, query, limit=5):
        raise OSError("recall failed")

    def list_memories(self, limit=50):
        raise OSError("list failed")

    def get_memory(self, memory_id):
        raise OSError("get failed")

    def update_memory(self, memory_id, text):
        raise OSError("update failed")

    def forget(self, memory_id):
        raise OSError("forget failed")

    def clear(self):
        raise OSError("clear failed")

    def health(self):
        raise OSError("health failed")

    def close(self):
        raise OSError("close failed")


@pytest.fixture(autouse=True)
def restore_registry(monkeypatch):
    yield
    monkeypatch.delenv("AGENTIC_PLUGIN_DIRS", raising=False)
    memory_factory.discover()


class TestNormalizeSpec:
    @pytest.mark.parametrize("empty", [None, "", {}, False])
    def test_empty_means_no_memory(self, empty):
        assert memory_factory.normalize_spec(empty) is None

    def test_a_bare_name_is_shorthand(self):
        assert memory_factory.normalize_spec("  SQLite ") == {"provider": "sqlite", "options": {}}

    def test_a_dict_keeps_its_extras_and_normalises_the_name(self):
        spec = memory_factory.normalize_spec({"provider": "File", "log": True, "recall": 3, "options": {"dir": "x"}})
        assert spec["provider"] == "file" and spec["log"] is True and spec["options"] == {"dir": "x"}

    @pytest.mark.parametrize("bad,message", [
        ({"options": {}}, "needs a \"provider\""),
        ({"provider": "  "}, "needs a \"provider\""),
        ({"provider": "file", "options": [1]}, "\"options\" must be an object"),
        (5, "invalid memory setting"),
        (["file"], "invalid memory setting"),
    ])
    def test_bad_specs_are_explained(self, bad, message):
        with pytest.raises(memory_factory.MemoryUnavailable, match=message):
            memory_factory.normalize_spec(bad)

    def test_null_options_become_empty(self):
        assert memory_factory.normalize_spec({"provider": "ram", "options": None})["options"] == {}


class TestBuildAndFallback:
    def test_no_spec_gives_the_null_memory(self, tmp_path):
        mem = memory_factory.build(None, "dev", str(tmp_path))
        assert isinstance(mem, NullMemory)

    def test_a_full_provider_needs_no_fallback(self, tmp_path):
        mem = memory_factory.build({"provider": "ram"}, "dev", str(tmp_path))
        assert mem.fallback is None and all(mem.supports(c) for c in ("events", "prompt", "facts"))

    def test_a_facts_only_provider_gets_the_file_fallback_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        mem = memory_factory.build({"provider": "factsy"}, "dev", str(tmp_path), default_dir=str(tmp_path / "mem"))
        assert mem.primary.name == "factsy" and mem.fallback.name == "file"
        assert "factsy" in mem.describe() and "file" in mem.describe() and "events, facts, prompt" in mem.describe()
        mem.append_event("tool", "- line one")
        mem.save_prompt("tip", "update")
        fact_id = mem.remember("alpha beta")
        assert (tmp_path / "mem" / "agent_log" / "dev.md").exists()            # events went to the fallback
        assert (tmp_path / "mem" / "agent_prompts" / "dev.json").exists()      # prompt went to the fallback
        assert not (tmp_path / "mem" / "agent_memories").exists()              # facts stayed with the primary
        assert mem.primary.items[fact_id] == "alpha beta"
        assert mem.recent_events(5) == ["- line one"] and mem.load_prompt() == "tip"

    def test_fallback_can_be_another_provider_with_options(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        spec = {"provider": "factsy", "fallback": "sqlite", "fallback_options": {"path": str(tmp_path / "fb.db")}}
        mem = memory_factory.build(spec, "dev", str(tmp_path))
        mem.save_prompt("tip", "update")
        assert mem.fallback.name == "sqlite" and (tmp_path / "fb.db").exists()

    def test_fallback_none_leaves_the_unsupported_groups_as_noops(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        mem = memory_factory.build({"provider": "factsy", "fallback": "none"}, "dev", str(tmp_path))
        assert mem.fallback is None and mem.supports("facts") and not mem.supports("events") and not mem.supports("prompt")
        assert mem.append_event("tool", "- x") is None
        assert mem.recent_events(3) == [] and mem.load_prompt() == "" and mem.prompt_history() == []
        assert mem.save_prompt("tip", "update") is False   # told it was NOT stored

    def test_unknown_fallback_is_an_error(self, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        with pytest.raises(memory_factory.MemoryUnavailable, match="unknown memory provider 'ghost'"):
            memory_factory.build({"provider": "factsy", "fallback": "ghost"}, "dev", str(tmp_path))


class TestComposedMemoryIsResilient:
    @pytest.fixture
    def flaky(self):
        return ComposedMemory(Boom("dev"))

    def test_every_failure_is_swallowed_and_recorded(self, flaky):
        assert flaky.append_event("k", "- l") is None
        assert flaky.recent_events(3) == [] and flaky.load_prompt() == "" and flaky.prompt_history() == []
        assert flaky.remember("x") is None and flaky.recall("x") == [] and flaky.list_memories() == []
        assert flaky.get_memory("1") is None and flaky.update_memory("1", "y") is None and flaky.forget("1") is False
        assert flaky.save_prompt("t", "a") is False
        assert len(flaky.errors) == 10                                   # 11 failures, history capped at the newest 10
        assert flaky.errors[-1] == "boom.save_prompt: OSError: prompt write failed"
        assert all(e.startswith("boom.") and "OSError" in e for e in flaky.errors)

    def test_error_history_is_capped(self, flaky):
        for _ in range(25):
            flaky.remember("x")
        assert len(flaky.errors) == 10

    def test_clear_health_and_close_never_raise(self, flaky):
        flaky.clear()
        ok, message = flaky.health()
        flaky.close()
        assert ok is False and "boom: OSError: health failed" in message
        assert any("boom.clear" in e for e in flaky.errors)

    def test_clear_wipes_both_primary_and_fallback_once_each(self, tmp_path):
        a, b = _Counting("a"), _Counting("b")
        ComposedMemory(a, b).clear()
        ComposedMemory(a, a).clear()   # same object twice -> cleared once
        assert (a.cleared, b.cleared) == (2, 1)

    def test_health_reports_every_part(self, tmp_path):
        mem = memory_factory.build({"provider": "ram"}, "dev", str(tmp_path))
        assert mem.health() == (True, "ram: ok")
        mem.close()


class _Counting(MemoryProvider):
    name = "counting"

    def __init__(self, label):
        self.label = label
        self.cleared = 0
        self.capabilities = frozenset({"facts"})

    def remember(self, text, metadata=None): ...
    def recall(self, query, limit=5): return []
    def list_memories(self, limit=50): return []
    def get_memory(self, memory_id): ...
    def update_memory(self, memory_id, text): ...
    def forget(self, memory_id): return False

    def clear(self):
        self.cleared += 1


class TestNullMemory:
    def test_everything_is_a_noop(self):
        mem = NullMemory()
        assert mem.append_event("k", "l") is None and mem.recent_events(3) == []
        assert mem.load_prompt() == "" and mem.save_prompt("t", "a") is False and mem.prompt_history() == []
        assert mem.remember("x") is None and mem.recall("x") == [] and mem.list_memories() == []
        assert mem.forget("1") is False and mem.clear() is None and mem.close() is None
        assert mem.health() == (True, "no memory configured") and mem.describe() == "no memory configured"
        assert not mem.supports("facts") and mem.errors == []


class TestHelpers:
    def test_safe_name_leaves_safe_names_alone_and_never_collides(self):
        assert safe_name("git_guru") == "git_guru" and safe_name("a.b-c") == "a.b-c"
        names = ["a/b", "a_b", "a b", "../x", "..x", ".x", "x", "", "...", "Ü"]
        assert len({safe_name(n) for n in names}) == len(names)
        assert all(os.sep not in safe_name(n) and not safe_name(n).startswith(".") for n in names)

    def test_context_resolves_relative_absolute_and_home_paths(self, tmp_path, monkeypatch):
        context = MemoryContext(base_dir=str(tmp_path), default_dir="memory")
        assert context.resolve("mem") == str(tmp_path / "mem")
        assert context.resolve(str(tmp_path / "abs")) == str(tmp_path / "abs")
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        assert context.resolve("~/x") == str(tmp_path / "x")

    def test_keyword_ranking(self):
        records = [MemoryRecord("1", "the cat sat on the mat"), MemoryRecord("2", "dogs bark loudly"),
                   MemoryRecord("3", "a cat and a dog and a cat")]
        found = rank_by_keywords("cat dog", records, 5)
        # exact words only (no stemming): "dogs" does not match "dog", so record 2 is not a hit
        assert [r.id for r in found] == ["3", "1"] and found[0].score == 1.0 and found[1].score == 0.5
        assert rank_by_keywords("zebra", records, 5) == []
        assert rank_by_keywords("", records, 5) == [] and rank_by_keywords(None, records, 5) == []
        assert len(rank_by_keywords("cat", records, 1)) == 1

    def test_ties_prefer_the_newest(self):
        records = [MemoryRecord("old", "cat"), MemoryRecord("new", "cat")]
        assert [r.id for r in rank_by_keywords("cat", records, 5)] == ["new", "old"]

    def test_provider_defaults_for_optional_groups(self):
        class FactsOnly(MemoryProvider):
            name = "x"
            def remember(self, text, metadata=None): ...
            def recall(self, query, limit=5): ...
            def list_memories(self, limit=50): ...
            def get_memory(self, memory_id): ...
            def update_memory(self, memory_id, text): ...
            def forget(self, memory_id): ...
            def clear(self): ...
        provider = FactsOnly("dev")
        for call in (lambda: provider.append_event("k", "l"), lambda: provider.recent_events(1), provider.load_prompt,
                     lambda: provider.save_prompt("t", "a"), provider.prompt_history):
            with pytest.raises(NotImplementedError):
                call()
        assert provider.health() == (True, "ok") and provider.close() is None and provider.availability() == (True, "ready")

    def test_describe_plugins_is_readable(self):
        lines = memory_factory.describe_plugins()
        assert any("file" in l and "events,facts,prompt" in l for l in lines)
