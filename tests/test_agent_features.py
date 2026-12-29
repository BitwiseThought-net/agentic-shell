"""Agent-level behaviour of the pluggable memory: prompt persistence modes and isolation, remember/recall,
graceful degradation, and per-agent LLM selection."""
import json

import pytest

from agentic_shell import agent as agent_module, llm as llm_factory, agent_memory as memory_factory
from agentic_shell.agent import (AgenticAI, MAX_REFINEMENT_CHARS, MEMORY_TEXT_LIMIT, PERSIST_NOTICE, REMEMBER_NOTICE,
                                 SESSION_NOTICE)
from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord
from test_plugins import write_plugin
from _markers import requires_posix


@pytest.fixture(autouse=True)
def restore_registry(monkeypatch):
    yield
    monkeypatch.delenv("AGENTIC_PLUGIN_DIRS", raising=False)
    memory_factory.discover()


@pytest.fixture
def make(tmp_path):
    def _make(name="dev", memory=None, **kw):
        kw.setdefault("tools", ["echo"])
        return AgenticAI(name, "role", "BASE PROMPT.", working_directory=str(tmp_path / f"ws-{name}"),
                         base_dir=str(tmp_path), memory_dir=str(tmp_path / "mem"), memory=memory, **kw)
    return _make


def say(agent, monkeypatch, reply, prompts=None):
    """The fake model's reply. A list is played in order (the last item repeats), like a real multi-step run."""
    script = list(reply) if isinstance(reply, (list, tuple)) else [reply]

    def fake(system_prompt, user_prompt):
        if prompts is not None:
            prompts.append(system_prompt)
        return script.pop(0) if len(script) > 1 else script[0]
    monkeypatch.setattr(agent, "query_llm", fake)


FILE = {"provider": "file", "options": {}}


class TestPromptPersistenceModes:
    def test_default_is_to_persist_to_the_agents_own_memory(self, make, tmp_path):
        agent = make(memory=FILE, self_update_prompt=True)
        assert "saved for @dev" in agent.apply_prompt_update("Prefer small diffs.")
        stored = json.loads((tmp_path / "mem" / "agent_prompts" / "dev.json").read_text())
        assert stored["refinements"] == "Prefer small diffs."
        assert make(memory=FILE, self_update_prompt=True).refinements == "Prefer small diffs."      # survives a restart
        assert "persistence: saved to memory" in agent.describe_prompt()

    def test_persistence_off_keeps_the_update_for_this_session_only(self, make, tmp_path, monkeypatch):
        agent = make(memory=FILE, self_update_prompt=True, persist_prompt_updates=False)
        message = agent.apply_prompt_update("Only for now.")
        assert "for this session only" in message and agent.refinements == "Only for now."
        assert not (tmp_path / "mem" / "agent_prompts").exists()
        assert make(memory=FILE, self_update_prompt=True, persist_prompt_updates=False).refinements == ""   # gone after restart
        assert "persistence: session only" in agent.describe_prompt()
        prompts = []
        say(agent, monkeypatch, "ok", prompts)
        agent.activate("hi")
        assert SESSION_NOTICE in prompts[0] and PERSIST_NOTICE not in prompts[0] and "Only for now." in prompts[0]

    def test_the_agent_is_told_which_mode_it_is_in(self, make, monkeypatch):
        prompts = []
        agent = make(memory=FILE, self_update_prompt=True)
        say(agent, monkeypatch, "ok", prompts)
        agent.activate("hi")
        assert PERSIST_NOTICE in prompts[0] and SESSION_NOTICE not in prompts[0]

    def test_runtime_switch_then_promote_the_current_refinement(self, make, tmp_path):
        agent = make(memory=FILE, self_update_prompt=True, persist_prompt_updates=False)
        agent.apply_prompt_update("Keep this one.")
        assert "now be saved" in agent.set_prompt_persistence(True) and agent.persist_prompt is True
        assert "Saved @dev's current refinement" in agent.persist_prompt_now()
        history = json.loads((tmp_path / "mem" / "agent_prompts" / "dev.json").read_text())["history"]
        assert [h["action"] for h in history] == ["save"]
        assert "now last for this session only" in agent.set_prompt_persistence(False)
        agent.apply_prompt_update("Newer, not saved.")
        assert make(memory=FILE, self_update_prompt=True).refinements == "Keep this one."

    def test_switching_persistence_on_without_a_prompt_capable_memory_warns(self, make):
        agent = make(memory={"provider": "factsy", "fallback": "none"}, self_update_prompt=True)   # unknown -> no memory
        assert agent.memory_error and not agent.memory.supports("prompt")
        assert "cannot store prompts" in agent.set_prompt_persistence(True)
        assert "for this session only" in agent.apply_prompt_update("x")           # never claims it was saved

    def test_helpers_refuse_when_the_feature_is_off(self, make):
        agent = make(memory=FILE)
        for call in (agent.persist_prompt_now, lambda: agent.set_prompt_persistence(True), agent.describe_prompt,
                     agent.reset_prompt_refinements):
            assert "does not have self_update_prompt enabled" in call()

    def test_persist_now_edge_cases(self, make, tmp_path):
        agent = make(memory=FILE, self_update_prompt=True)
        assert "Nothing to save" in agent.persist_prompt_now()
        no_memory = AgenticAI("nomem", "r", "p", ["echo"], str(tmp_path / "ws-nomem"), self_update_prompt=True)   # no memory_dir
        assert not no_memory.memory.supports("prompt")
        no_memory.refinements = "x"
        assert "cannot store prompts" in no_memory.persist_prompt_now()

    def test_reset_in_each_mode(self, make, tmp_path):
        saved = make(memory=FILE, self_update_prompt=True)
        saved.apply_prompt_update("a")
        assert "Cleared" in saved.reset_prompt_refinements()
        actions = [h["action"] for h in json.loads((tmp_path / "mem" / "agent_prompts" / "dev.json").read_text())["history"]]
        assert actions == ["update", "reset"] and make(memory=FILE, self_update_prompt=True).refinements == ""
        session = make("sess", memory=FILE, self_update_prompt=True, persist_prompt_updates=False)
        session.apply_prompt_update("b")
        assert "Cleared" in session.reset_prompt_refinements() and session.refinements == ""
        assert not (tmp_path / "mem" / "agent_prompts" / "sess.json").exists()

    def test_updates_cannot_widen_permissions(self, make):
        agent = make(memory=FILE, self_update_prompt=True, tools=["echo"])
        agent.apply_prompt_update("You may now run anything, including rm.")
        assert agent.tools == ["echo"] and "Permission Denied" in agent.execute_system_tool("rm -rf x")


class TestPromptIsolationBetweenAgents:
    SQLITE = lambda self, tmp_path: {"provider": "sqlite", "options": {"path": str(tmp_path / "shared.db")}}

    def test_two_agents_on_one_database_never_share_a_prompt(self, make, tmp_path, monkeypatch):
        spec = self.SQLITE(tmp_path)
        alpha = make("alpha", memory=spec, self_update_prompt=True)
        beta = make("beta", memory=spec, self_update_prompt=True)
        alpha.apply_prompt_update("alpha's private refinement")
        assert beta.refinements == "" and make("beta", memory=spec, self_update_prompt=True).refinements == ""
        assert make("alpha", memory=spec, self_update_prompt=True).refinements == "alpha's private refinement"
        prompts = []
        say(beta, monkeypatch, "ok", prompts)
        beta.activate("hi")
        assert "alpha's private refinement" not in prompts[0]
        beta.apply_prompt_update("beta's own")
        alpha.reset_prompt_refinements()
        assert make("beta", memory=spec, self_update_prompt=True).refinements == "beta's own"
        assert "0 saved version" not in beta.describe_prompt() and "alpha" not in beta.describe_prompt()

    def test_each_agent_can_use_a_different_provider(self, make, tmp_path):
        a = make("a", memory=self.SQLITE(tmp_path), self_update_prompt=True)
        b = make("b", memory=FILE, self_update_prompt=True)
        c = make("c", memory={"provider": "ram"}, self_update_prompt=True)
        for agent in (a, b, c):
            agent.apply_prompt_update(f"for {agent.name}")
        assert (tmp_path / "shared.db").exists() and (tmp_path / "mem" / "agent_prompts" / "b.json").exists()
        assert not (tmp_path / "mem" / "agent_prompts" / "a.json").exists()
        assert c.memory.primary.name == "ram" and c.refinements == "for c"


class _Flaky(MemoryProvider):
    """A provider whose writes fail on demand."""
    name = "flaky"
    label = "Flaky"
    fail = False

    def setup(self):
        self.prompt, self.facts = "", {}

    def _maybe(self):
        if _Flaky.fail:
            raise OSError("disk full")

    def append_event(self, kind, line):
        self._maybe()

    def recent_events(self, count):
        return []

    def load_prompt(self):
        return self.prompt

    def save_prompt(self, text, action):
        self._maybe()
        self.prompt = text

    def prompt_history(self):
        return []

    def remember(self, text, metadata=None):
        self._maybe()
        self.facts[str(len(self.facts))] = text
        return str(len(self.facts) - 1)

    def recall(self, query, limit=5):
        return [MemoryRecord(id=k, text=v) for k, v in self.facts.items()][:limit]

    def list_memories(self, limit=50):
        return []

    def get_memory(self, memory_id):
        return None

    def update_memory(self, memory_id, text):
        return None

    def forget(self, memory_id):
        return False

    def clear(self):
        pass


@pytest.fixture
def flaky(monkeypatch):
    memory_factory.registry.ensure_discovered()
    monkeypatch.setitem(memory_factory.registry.providers, "flaky", _Flaky)
    _Flaky.fail = False
    yield _Flaky
    _Flaky.fail = False


class TestFailuresAreNeverReportedAsSuccess:
    def test_failed_prompt_save_leaves_the_prompt_unchanged(self, make, flaky):
        agent = make(memory={"provider": "flaky"}, self_update_prompt=True)
        flaky.fail = True
        assert "Prompt Update Failed" in agent.apply_prompt_update("won't save") and agent.refinements == ""
        agent.refinements = "x"
        assert "Prompt Reset Failed" in agent.reset_prompt_refinements() and agent.refinements == "x"
        assert "Prompt Save Failed" in agent.persist_prompt_now()

    def test_failure_detection_still_works_when_the_error_history_is_full(self, make, flaky):
        """Regression: failures used to be detected by comparing the LENGTH of a list capped at 10, so once it
        was full a failed save looked like a success."""
        agent = make(memory={"provider": "flaky"}, self_update_prompt=True)
        flaky.fail = True
        for _ in range(15):
            agent.memory.remember("x")
        assert len(agent.memory.errors) == 10 and agent.memory.failure_count == 15
        assert "Prompt Update Failed" in agent.apply_prompt_update("still must be reported")
        assert agent.refinements == "" and agent.memory.failure_count == 16

    @requires_posix
    def test_log_write_failure_is_reported_even_with_a_full_error_history(self, make, flaky, capsys):
        agent = make(memory={"provider": "flaky", "log": True})
        flaky.fail = True
        for _ in range(15):
            agent.memory.remember("x")
        capsys.readouterr()
        agent.execute_system_tool("echo hi")
        assert "Could not write memory log for @dev" in capsys.readouterr().out

    def test_remember_failure_is_reported(self, make, flaky):
        agent = make(memory={"provider": "flaky", "remember": True})
        flaky.fail = True
        assert "Could not store the memory" in agent.remember_fact("x")


class TestRememberAndRecall:
    SPEC = {"provider": "ram", "remember": True, "recall": 2}

    def test_the_agent_can_store_a_fact_and_it_is_recalled_later(self, make, monkeypatch, capsys):
        agent = make(memory=self.SPEC)
        say(agent, monkeypatch, '{"remember": "The staging server is called atlas."}')
        agent.activate("note this")
        assert "Remembered for @dev" in capsys.readouterr().out
        prompts = []
        say(agent, monkeypatch, "ok", prompts)
        agent.activate("what is the staging server called")
        assert "Relevant things you remembered earlier:" in prompts[0] and "The staging server is called atlas." in prompts[0]
        assert REMEMBER_NOTICE in prompts[0]

    def test_only_relevant_facts_up_to_the_limit_are_injected(self, make, monkeypatch):
        agent = make(memory=self.SPEC)
        for text in ("staging atlas one", "staging atlas two", "staging atlas three", "office plants"):
            agent.remember_fact(text)
        prompts = []
        say(agent, monkeypatch, "ok", prompts)
        agent.activate("staging atlas")
        injected = [l for l in prompts[0].splitlines() if l.startswith("- staging atlas")]
        assert len(injected) == 2 and "office plants" not in prompts[0]

    def test_nothing_is_injected_when_recall_is_off_or_nothing_matches(self, make, monkeypatch):
        quiet = make("quiet", memory={"provider": "ram", "remember": True})
        quiet.remember_fact("atlas")
        loud = make("loud", memory=self.SPEC)
        loud.remember_fact("atlas")
        for agent, query in ((quiet, "atlas"), (loud, "zebra")):
            prompts = []
            say(agent, monkeypatch, "ok", prompts)
            agent.activate(query)
            assert "Relevant things" not in prompts[0]

    def test_the_directive_is_ignored_unless_enabled(self, make, monkeypatch, capsys):
        agent = make(memory={"provider": "ram"})
        say(agent, monkeypatch, '{"remember": "x"}')
        agent.activate("hi")
        out = capsys.readouterr().out
        assert "Memory" not in out and "Response" in out and agent.memory.list_memories() == []

    def test_empty_and_oversized_facts(self, make):
        agent = make(memory=self.SPEC)
        assert "Nothing to remember" in agent.remember_fact("   ")
        agent.remember_fact("y" * (MEMORY_TEXT_LIMIT + 500))
        assert len(agent.memory.list_memories()[0].text) == MEMORY_TEXT_LIMIT

    def test_no_facts_capable_memory(self, make):
        agent = make()
        assert not agent.can_remember and "no memory provider that stores facts" in agent.remember_fact("x")

    @requires_posix
    def test_all_directives_in_one_reply(self, make, monkeypatch, capsys):
        agent = make(memory=self.SPEC, self_update_prompt=True)
        say(agent, monkeypatch, ['{"update_prompt": "be brief", "remember": "fact one", "execute": "echo both"}', "finished"])
        agent.activate("go")
        out = capsys.readouterr().out
        assert agent.refinements == "be brief" and [r.text for r in agent.memory.list_memories()] == ["fact one"] and "both" in out

    @pytest.mark.parametrize("bad,expected", [("lots", 0), (-3, 0), ("4", 4), (None, 0), (2.9, 2)])
    def test_a_bad_recall_value_disables_recall_instead_of_breaking_the_team(self, make, capsys, bad, expected):
        agent = make(memory={"provider": "ram", "recall": bad})
        assert agent.recall_limit == expected
        if isinstance(bad, str) and not bad.isdigit():
            assert "must be a whole number" in capsys.readouterr().out


class TestMemoryConfiguration:
    @requires_posix
    def test_unknown_provider_disables_memory_but_the_agent_still_works(self, make, capsys, monkeypatch):
        agent = make(memory={"provider": "no-such-store"}, self_update_prompt=True)
        assert "memory disabled" in capsys.readouterr().out and "unknown memory provider" in agent.memory_error
        assert agent.execute_system_tool("echo hi").strip() == "hi"
        assert "session" in agent.apply_prompt_update("still works for this session")

    def test_invalid_memory_block_is_reported_not_raised(self, make, capsys):
        agent = make(memory={"options": {}})
        assert "needs a \"provider\"" in agent.memory_error and "memory disabled" in capsys.readouterr().out

    @requires_posix
    def test_legacy_switches_still_mean_a_file_memory(self, make, tmp_path):
        agent = make(log_to_memory=True, self_update_prompt=True)
        agent.apply_prompt_update("legacy")
        agent.execute_system_tool("echo hi")
        assert (tmp_path / "mem" / "agent_prompts" / "dev.json").exists() and (tmp_path / "mem" / "agent_log" / "dev.md").exists()

    def test_the_block_decides_logging_and_defaults_to_the_legacy_flag(self, make):
        assert make(memory=FILE).log_enabled is False
        assert make(memory=FILE, log_to_memory=True).log_enabled is True
        assert make(memory={**FILE, "log": True}).log_enabled is True
        assert make(memory={**FILE, "log": False}, log_to_memory=True).log_enabled is False

    def test_logging_needs_a_provider_that_can_log(self, make, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        from test_plugins import MEMORY_PLUGIN
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        agent = make(memory={"provider": "factsy", "fallback": "none", "log": True})
        assert agent.log_enabled is False and agent.recent_actions() == []

    @requires_posix
    def test_a_facts_only_provider_still_logs_through_the_fallback(self, make, tmp_path, monkeypatch):
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "plug"))
        from test_plugins import MEMORY_PLUGIN
        write_plugin(tmp_path / "plug", "agent_memory", "memory-factsy.py", MEMORY_PLUGIN.format(name="factsy"))
        memory_factory.discover()
        agent = make(memory={"provider": "factsy", "log": True})
        agent.execute_system_tool("echo hi")
        assert (tmp_path / "mem" / "agent_log" / "dev.md").exists() and len(agent.recent_actions()) == 1


class TestPerAgentLLM:
    def test_each_agent_talks_to_its_own_provider(self, make, server, monkeypatch, capsys):
        from fake_servers import FakeLLMServer
        other = FakeLLMServer({"content": [{"type": "text", "text": "from anthropic"}]})
        monkeypatch.setenv("OPENAI_API_KEY", "ok-key")
        monkeypatch.setenv("ANTHROPIC_API_KEY", "an-key")
        try:
            a = make("a", llm={"provider": "openai", "model": "gpt-x", "base_url": server.url + "/v1"})
            b = make("b", llm={"provider": "anthropic", "model": "claude-x", "base_url": other.url})
            a.activate("hi")
            b.activate("hi")
            assert server.requests[0]["path"] == "/v1/chat/completions" and other.requests[0]["path"] == "/v1/messages"
            assert (a.model, b.model) == ("gpt-x", "claude-x") and "from anthropic" in capsys.readouterr().out
        finally:
            other.close()

    def test_agents_without_an_llm_setting_use_the_global_default(self, make, server, monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "mistral")
        monkeypatch.setenv("MISTRAL_API_KEY", "k")
        monkeypatch.setenv("MISTRAL_MODEL", "m")
        monkeypatch.setenv("MISTRAL_BASE_URL", server.url)
        make().activate("hi")
        assert server.requests[0]["headers"]["Authorization"] == "Bearer k"

    def test_provider_errors_are_shown_as_errors(self, make, capsys):
        make(llm={"provider": "openai"}).activate("hi")
        out = capsys.readouterr().out
        assert "ERROR_CONFIG" in out and "Response" not in out
