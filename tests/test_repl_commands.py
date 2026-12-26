"""The interactive commands for memory, prompts, plugins and LLM backends, driven through the real main() loop."""
import json
import runpy
import os

import pytest

from agentic_shell import llm as llm_factory, agent_memory as memory_factory, repl
from agentic_shell.team import AI_AGENTS
from test_agent_features import _Flaky
from test_memory_core import Boom
from test_plugins import LLM_PLUGIN, MEMORY_PLUGIN, write_plugin
from test_shell_main import _feed_inputs

AGENTS = {"team_name": "T", "agents": [
    {"name": "dev", "role": "developer", "allowed_tools": ["echo"], "working_directory": "./ws-dev",
     "self_update_prompt": True,
     "memory": {"provider": "file", "options": {"dir": "mem"}, "log": True, "recall": 3, "remember": True}},
    {"name": "plain", "role": "no memory", "allowed_tools": ["echo"], "working_directory": "./ws-plain"},
]}


@pytest.fixture(autouse=True)
def restore_registries(monkeypatch):
    yield
    monkeypatch.delenv("AGENTIC_PLUGIN_DIRS", raising=False)
    llm_factory.discover()
    memory_factory.discover()


@pytest.fixture
def project(isolated_cwd):
    (isolated_cwd / "agents.json").write_text(json.dumps(AGENTS))
    return isolated_cwd


def run(monkeypatch, capsys, *lines):
    _feed_inputs(monkeypatch, list(lines) + ["exit"])
    repl.main()
    return capsys.readouterr().out


class TestMemoryCommand:
    def test_usage_and_unknown_agent(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:memory", "shell:memory @ghost", "shell:memory dev frobnicate")
        assert out.count("Usage: shell:memory") == 2 and "Agent @ghost not found" in out

    def test_status(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:memory @dev")
        assert "Memory for @dev: File memory [file]" in out and "health : ✅" in out
        assert "log    : on   recall: 3   agent may remember: yes" in out

    def test_add_list_search_forget_roundtrip(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:memory dev list", "shell:memory dev add The staging server is atlas",
                  "shell:memory dev list", "shell:memory dev search staging", "shell:memory dev search zebra")
        assert "(no memories)" in out and "✅ Stored (id " in out and "(no matches)" in out
        assert out.count("The staging server is atlas") == 2          # once in list, once in search
        fact_id = json.loads((project / "mem" / "agent_memories" / "dev.json").read_text())[0]["id"]
        out = run(monkeypatch, capsys, f"shell:memory dev forget {fact_id}", f"shell:memory dev forget {fact_id}", "shell:memory dev list")
        assert "✅ Forgotten." in out and "ℹ️ No such memory" in out and "(no memories)" in out

    def test_list_limit(self, project, monkeypatch, capsys):
        run(monkeypatch, capsys, *[f"shell:memory dev add fact {i}" for i in range(4)])
        out = run(monkeypatch, capsys, "shell:memory dev list 2")
        assert out.count("fact ") == 2

    def test_clear_needs_explicit_confirmation(self, project, monkeypatch, capsys):
        run(monkeypatch, capsys, "shell:memory dev add keep me")
        out = run(monkeypatch, capsys, "shell:memory dev clear")
        assert "Run: shell:memory dev clear yes" in out
        assert json.loads((project / "mem" / "agent_memories" / "dev.json").read_text())[0]["text"] == "keep me"
        out = run(monkeypatch, capsys, "shell:memory dev clear yes", "shell:memory dev list")
        assert "Cleared ALL memory held for @dev" in out and "(no memories)" in out

    def test_clear_also_forgets_the_agents_prompt_refinement(self, project, monkeypatch, capsys):
        run(monkeypatch, capsys)  # loads the team
        _feed_inputs(monkeypatch, ["shell:memory dev clear yes", "exit"])
        repl.main()
        AI_AGENTS["dev"].refinements = "x"
        AI_AGENTS["dev"].apply_prompt_update("temp")
        AI_AGENTS["dev"].memory.clear()
        assert AI_AGENTS["dev"].memory.load_prompt() == ""

    def test_an_agent_without_memory_says_so_instead_of_pretending(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:memory plain", "shell:memory plain add x", "shell:memory plain clear yes",
                  "shell:memory plain list")
        assert "no memory configured" in out and out.count("has no memory configured") == 3
        assert "Stored" not in out and "Cleared" not in out

    def test_an_agent_whose_memory_failed_to_start_shows_why(self, project, monkeypatch, capsys):
        bad = json.loads((project / "agents.json").read_text())
        bad["agents"][0]["memory"] = {"provider": "no-such-store"}
        (project / "agents.json").write_text(json.dumps(bad))
        out = run(monkeypatch, capsys, "shell:memory dev", "shell:memory dev add x")
        assert "memory disabled" in out and "❌ unknown memory provider 'no-such-store'" in out
        assert "has no memory configured (unknown memory provider" in out

    def test_provider_failures_are_printed_not_raised(self, project, monkeypatch, capsys):
        memory_factory.registry.ensure_discovered()
        monkeypatch.setitem(memory_factory.registry.providers, "flaky", _Flaky)
        cfg = json.loads((project / "agents.json").read_text())
        cfg["agents"][0]["memory"] = {"provider": "flaky", "log": False}
        (project / "agents.json").write_text(json.dumps(cfg))
        monkeypatch.setattr(memory_factory, "discover", lambda roots=None: None)   # keep the injected provider
        _Flaky.fail = True
        try:
            out = run(monkeypatch, capsys, "shell:memory dev add boom", "shell:memory dev list", "shell:memory dev search x",
                      "shell:memory dev forget 1", "shell:memory dev clear yes", "shell:memory dev")
        finally:
            _Flaky.fail = False
        assert "flaky.remember: OSError: disk full" in out and "⚠️ flaky.remember" in out
        assert "✅ Stored" not in out and "✅ Forgotten" not in out        # nothing was claimed that did not happen
        assert out.count("(no memories)") == 1 and "(no matches)" in out and "ℹ️ No such memory" in out


class TestMemoryCommandReportsEveryProviderFailure:
    def test_each_subcommand_prints_the_failure(self, project, monkeypatch, capsys):
        memory_factory.registry.ensure_discovered()
        Boom.capabilities = frozenset({"events", "prompt", "facts"})
        monkeypatch.setitem(memory_factory.registry.providers, "boom", Boom)
        cfg = json.loads((project / "agents.json").read_text())
        cfg["agents"][0]["memory"] = {"provider": "boom"}
        (project / "agents.json").write_text(json.dumps(cfg))
        monkeypatch.setattr(memory_factory, "discover", lambda roots=None: None)
        out = run(monkeypatch, capsys, "shell:memory dev list", "shell:memory dev search x", "shell:memory dev add y",
                  "shell:memory dev forget 1", "shell:memory dev clear yes", "shell:memory dev")
        for operation in ("list_memories", "recall", "remember", "forget", "clear"):
            assert f"boom.{operation}: OSError" in out, operation
        assert "✅ Stored" not in out and "✅ Forgotten" not in out and "health : ❌" in out


class TestPromptCommand:
    def test_show_reset_persist_save(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:prompt dev", "shell:prompt @dev persist off", "shell:prompt dev show")
        assert "persistence: saved to memory" in out and "now last for this session only" in out and "persistence: session only" in out
        out = run(monkeypatch, capsys, "shell:prompt dev persist on", "shell:prompt dev save", "shell:prompt dev reset")
        assert "now be saved to its private memory" in out and "Nothing to save" in out and "Cleared prompt refinements" in out

    def test_usage_and_errors(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:prompt", "shell:prompt ghost", "shell:prompt dev persist maybe",
                  "shell:prompt dev explode", "shell:prompt dev persist")
        assert out.count("Usage: shell:prompt") == 4 and "Agent @ghost not found" in out

    def test_agent_without_the_feature(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:prompt plain", "shell:prompt plain persist on", "shell:prompt plain save")
        assert out.count("does not have self_update_prompt enabled") == 3


class TestPluginsCommand:
    def test_lists_every_provider_kind(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:plugins")
        assert "LLM providers (plugins/llm/*.py):" in out and "Memory providers (plugins/agent_memory/*.py):" in out
        for name in ("ollama", "bedrock", "anthropic", "file", "sqlite", "langgraph", "mem0"):
            assert name in out
        assert "Plugin folders:" in out

    def test_a_file_dropped_in_mid_session_appears_after_reload(self, project, monkeypatch, capsys, tmp_path):
        extra = tmp_path / "extra"
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(extra))
        _feed_inputs(monkeypatch, ["shell:plugins", "PLUGIN-WRITTEN-HERE", "shell:reload", "shell:plugins", "exit"])

        def dropper(line):
            write_plugin(extra, "agent_memory", "memory-dropped.py", MEMORY_PLUGIN.format(name="zorkmem"))
            write_plugin(extra, "llm", "llm-zorkllm.py", LLM_PLUGIN.replace("acme", "zorkllm").replace("Acme", "Zorkllm").replace("ACME", "ZORKLLM"))
        monkeypatch.setattr(repl.ps, "run_native_command", dropper)
        repl.main()
        out = capsys.readouterr().out
        first, second = out.split("Plugin folders:")[0], out.split("Plugin folders:")[1]
        assert "zorkmem" not in first and "zorkllm" not in first
        assert "zorkmem" in second and "zorkllm" in second

    def test_broken_plugins_are_listed_with_their_error(self, project, monkeypatch, capsys, tmp_path):
        write_plugin(tmp_path / "extra", "agent_memory", "memory-broken.py", "raise RuntimeError('kaboom')\n")
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path / "extra"))
        out = run(monkeypatch, capsys, "shell:plugins")
        assert "❌" in out and "memory-broken.py" in out and "RuntimeError: kaboom" in out


class TestLlmCommand:
    def test_default_backend_status(self, project, monkeypatch, capsys):
        out = run(monkeypatch, capsys, "shell:llm")
        assert "LLM backend: local Ollama" in out

    def test_a_named_agents_backend(self, project, monkeypatch, capsys, server):
        cfg = json.loads((project / "agents.json").read_text())
        cfg["agents"][0]["llm"] = {"provider": "groq", "model": "m", "base_url": server.url, "api_key_env": "MY_GROQ"}
        (project / "agents.json").write_text(json.dumps(cfg))
        monkeypatch.setenv("MY_GROQ", "secret-groq-key")
        out = run(monkeypatch, capsys, "shell:llm dev", "shell:llm @ghost")
        assert "LLM backend: Groq" in out and "reachable (HTTP 200)" in out and "secret-groq-key" not in out
        assert "Agent @ghost not found" in out

    def test_remote_backends_are_checked_at_startup_but_local_ones_are_not(self, project, monkeypatch, capsys, server):
        local = run(monkeypatch, capsys)
        assert "reachable" not in local and "LLM backend" not in local
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        monkeypatch.setenv("OPENAI_MODEL", "m")
        monkeypatch.setenv("OPENAI_BASE_URL", server.url + "/v1")
        remote = run(monkeypatch, capsys)
        assert "LLM backend: OpenAI" in remote and "reachable (HTTP 200)" in remote


class TestLauncher:
    def test_the_launcher_runs_the_shell_and_ignores_extra_arguments(self, isolated_cwd, monkeypatch, capsys):
        import sys
        launcher = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shell.py")
        monkeypatch.setattr(sys, "argv", [launcher, "llm"])
        _feed_inputs(monkeypatch, ["exit"])
        runpy.run_path(launcher, run_name="__main__")
        assert "Exiting custom shell." in capsys.readouterr().out

    def test_importing_the_launcher_starts_nothing(self, monkeypatch, capsys):
        launcher = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shell.py")
        monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("must not prompt on import"))
        namespace = runpy.run_path(launcher, run_name="not_main")
        assert callable(namespace["main"])
