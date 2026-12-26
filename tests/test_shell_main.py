"""
Tests for the interactive `main()` loop.

`main()` blocks on `input()` forever until it sees "exit"/"quit", so every
test here drives it by monkeypatching `builtins.input` with a canned
sequence of commands ending in "exit". `load_env_config`/`load_agent_team`
are exercised for real against an isolated cwd (no .env/agents.json
present), which is a harmless no-op path already covered by their own
test modules.
"""
import builtins

import pytest

from agentic_shell import agent as agent_mod, repl, team
import help_manager
from _markers import requires_posix


def _feed_inputs(monkeypatch, commands):
    """
    Feeds `commands` to builtins.input() one at a time. An entry that is an
    exception instance is raised instead of returned, so tests can simulate
    Ctrl+D (EOFError) / Ctrl+C (KeyboardInterrupt) at a given point.
    """
    responses = iter(commands)

    def fake_input(prompt=""):
        item = next(responses)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(builtins, "input", fake_input)


class TestMainLoopControl:
    def test_exits_cleanly_on_exit_command(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    def test_exits_cleanly_on_quit_command(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["quit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    def test_blank_input_is_ignored_and_loop_continues(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["", "   ", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    def test_unrecognized_command_does_not_crash(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["totally-unknown-command --flag", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    def test_eof_exits_cleanly(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, [EOFError()])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    def test_keyboard_interrupt_exits_cleanly(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, [KeyboardInterrupt()])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out


class TestMainNativeFallThrough:
    @requires_posix
    def test_unmatched_command_is_forwarded_to_bash(self, isolated_cwd, monkeypatch, capfd):
        _feed_inputs(monkeypatch, ["echo from-native-shell", "exit"])
        repl.main()
        out = capfd.readouterr().out
        # subprocess.run(shell=True) inherits the real stdout fd, so this
        # needs file-descriptor-level capture rather than capsys.
        assert "from-native-shell" in out

    def test_failed_native_command_does_not_crash(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["this_binary_does_not_exist_xyz", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Exiting custom shell." in out

    @requires_posix
    def test_subprocess_error_during_fallthrough_is_reported(self, isolated_cwd, monkeypatch, capsys):
        import subprocess as subprocess_module

        def fake_run(*args, **kwargs):
            raise OSError("could not spawn shell")

        monkeypatch.setattr(subprocess_module, "run", fake_run)
        _feed_inputs(monkeypatch, ["echo hi", "exit"])
        repl.main()
        err = capsys.readouterr().err
        assert "Error: could not spawn shell" in err


class TestMainAgentRouting:
    def test_at_agent_summons_known_agent(self, isolated_cwd, monkeypatch):
        team.AI_AGENTS.clear()
        agent = agent_mod.AgenticAI(
            name="dev", role="developer", system_prompt="p",
            tools=["all"], working_directory=str(isolated_cwd / "ws"),
        )
        team.AI_AGENTS["dev"] = agent
        activated_with = {}
        monkeypatch.setattr(agent, "activate", lambda message: activated_with.setdefault("message", message))

        _feed_inputs(monkeypatch, ["@dev check status please", "exit"])
        repl.main()

        assert activated_with["message"] == "check status please"

    def test_at_unknown_agent_reports_not_found(self, isolated_cwd, monkeypatch, capsys):
        team.AI_AGENTS.clear()
        _feed_inputs(monkeypatch, ["@ghost hello", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "@ghost not found" in out


class TestMainHelpCommand:
    def test_help_invokes_display_help(self, isolated_cwd, monkeypatch, capsys):
        called = {}

        def fake_display_help(agents):
            called["agents"] = agents

        monkeypatch.setattr(help_manager, "display_help", fake_display_help)
        _feed_inputs(monkeypatch, ["help", "exit"])
        repl.main()
        assert "agents" in called


class TestMainCdCommand:
    def test_cd_changes_directory(self, isolated_cwd, monkeypatch):
        target = isolated_cwd / "subdir"
        target.mkdir()
        _feed_inputs(monkeypatch, [f"cd {target}", "exit"])
        repl.main()
        import os
        assert os.getcwd() == str(target)

    def test_cd_with_no_args_defaults_to_current_directory(self, isolated_cwd, monkeypatch):
        _feed_inputs(monkeypatch, ["cd", "exit"])
        # Should not raise even with no destination argument.
        repl.main()

    def test_cd_to_nonexistent_directory_reports_error_without_crashing(
        self, isolated_cwd, monkeypatch, capsys,
    ):
        _feed_inputs(monkeypatch, ["cd /no/such/path/xyz", "exit"])
        repl.main()
        err = capsys.readouterr().err
        assert "cd:" in err


class TestMainReloadCommand:
    def test_shell_reload_reloads_env_and_agents(self, isolated_cwd, monkeypatch, capsys):
        env_calls = []
        agent_calls = []
        monkeypatch.setattr(repl, "load_env_config", lambda path: env_calls.append(path))
        monkeypatch.setattr(repl, "load_agent_team", lambda path: agent_calls.append(path))
        _feed_inputs(monkeypatch, ["shell:reload", "exit"])
        repl.main()
        # Called once at startup, once on reload.
        env_path = str(isolated_cwd / ".env")
        agents_path = str(isolated_cwd / "agents.json")
        assert env_calls.count(env_path) == 2
        assert agent_calls.count(agents_path) == 2
        out = capsys.readouterr().out
        assert "synchronized" in out


class TestMainAddToolCommand:
    def test_addtool_with_missing_args_shows_usage(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["shell:addtool", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Usage: shell:addtool" in out

    def test_addtool_with_only_one_arg_shows_usage(self, isolated_cwd, monkeypatch, capsys):
        _feed_inputs(monkeypatch, ["shell:addtool dev", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Usage: shell:addtool" in out

    def test_addtool_adds_new_tool_to_known_agent(self, isolated_cwd, monkeypatch, capsys):
        team.AI_AGENTS.clear()
        agent = agent_mod.AgenticAI(
            name="dev", role="developer", system_prompt="p",
            tools=["git"], working_directory=str(isolated_cwd / "ws"),
        )
        team.AI_AGENTS["dev"] = agent

        _feed_inputs(monkeypatch, ["shell:addtool dev docker", "exit"])
        repl.main()

        assert "docker" in agent.tools
        out = capsys.readouterr().out
        assert "Added tool 'docker' to @dev" in out

    def test_addtool_strips_at_symbol_from_agent_name(self, isolated_cwd, monkeypatch):
        team.AI_AGENTS.clear()
        agent = agent_mod.AgenticAI(
            name="dev", role="developer", system_prompt="p",
            tools=["git"], working_directory=str(isolated_cwd / "ws"),
        )
        team.AI_AGENTS["dev"] = agent

        _feed_inputs(monkeypatch, ["shell:addtool @dev docker", "exit"])
        repl.main()
        assert "docker" in agent.tools

    def test_addtool_does_not_duplicate_existing_tool(self, isolated_cwd, monkeypatch, capsys):
        team.AI_AGENTS.clear()
        agent = agent_mod.AgenticAI(
            name="dev", role="developer", system_prompt="p",
            tools=["git"], working_directory=str(isolated_cwd / "ws"),
        )
        team.AI_AGENTS["dev"] = agent

        _feed_inputs(monkeypatch, ["shell:addtool dev git", "exit"])
        repl.main()

        assert agent.tools.count("git") == 1
        out = capsys.readouterr().out
        assert "already assigned" in out

    def test_addtool_for_unknown_agent_reports_not_found(self, isolated_cwd, monkeypatch, capsys):
        team.AI_AGENTS.clear()
        _feed_inputs(monkeypatch, ["shell:addtool ghost docker", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "@ghost not found" in out


class TestScriptEntryPoint:
    """`./shell.py` must actually start the REPL when executed as a script."""

    def test_running_as_script_invokes_main(self, isolated_cwd, monkeypatch, capsys):
        import os
        import runpy

        monkeypatch.setattr("builtins.input", lambda _prompt="": "exit")
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shell.py")
        runpy.run_path(script, run_name="__main__")
        assert "Exiting custom shell." in capsys.readouterr().out


class TestMainRobustness:
    def test_reload_still_finds_config_after_cd(self, isolated_cwd, monkeypatch, capsys, tmp_path_factory):
        import json
        (isolated_cwd / "agents.json").write_text(json.dumps(
            {"team_name": "T", "agents": [{"name": "a", "working_directory": "./ws"}]}))
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        _feed_inputs(monkeypatch, [f"cd {elsewhere}", "shell:reload", "exit"])
        repl.main()
        out = capsys.readouterr().out
        assert "Failed to load agent configuration" not in out
        assert not (elsewhere / "ws").exists()

    def test_cd_handles_quoted_path_with_spaces(self, isolated_cwd, monkeypatch):
        import os
        target = isolated_cwd / "dir with  spaces"
        target.mkdir()
        _feed_inputs(monkeypatch, [f'cd "{target}"', "exit"])
        repl.main()
        assert os.getcwd() == str(target)

    def test_cd_expands_tilde(self, isolated_cwd, monkeypatch):
        import os
        monkeypatch.setenv("HOME", str(isolated_cwd))
        monkeypatch.setenv("USERPROFILE", str(isolated_cwd))  # what "~" expands from on Windows
        sub = isolated_cwd / "sub"
        sub.mkdir()
        _feed_inputs(monkeypatch, ["cd ~/sub", "exit"])
        repl.main()
        assert os.getcwd() == str(sub)

    def test_agent_message_preserves_original_spacing(self, isolated_cwd, monkeypatch, make_agent):
        received = []
        agent = make_agent(name="bot")
        monkeypatch.setattr(agent, "activate", lambda q: received.append(q))
        monkeypatch.setattr(repl, "load_agent_team", lambda path: team.AI_AGENTS.update(bot=agent))
        _feed_inputs(monkeypatch, ['@bot  commit -m   "a  b"', "exit"])
        repl.main()
        assert received == ['commit -m   "a  b"']

    def test_agent_with_no_message_gets_empty_string(self, isolated_cwd, monkeypatch, make_agent):
        received = []
        agent = make_agent(name="bot")
        monkeypatch.setattr(agent, "activate", lambda q: received.append(q))
        monkeypatch.setattr(repl, "load_agent_team", lambda path: team.AI_AGENTS.update(bot=agent))
        _feed_inputs(monkeypatch, ["@bot", "exit"])
        repl.main()
        assert received == [""]
