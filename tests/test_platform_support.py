"""
Platform support: Windows-aware parsing/permissions, and PowerShell (or bash/system) as the
native shell. Windows logic is exercised everywhere by simulating the platform
(`shell.IS_WINDOWS`); the PowerShell integration tests run a real `pwsh` and skip if absent.
"""
import base64
import os
import shutil
import subprocess
import sys

import pytest

import shell
from test_shell_main import _feed_inputs
from _markers import requires_posix

PWSH = shutil.which("pwsh")
needs_pwsh = pytest.mark.skipif(PWSH is None, reason="PowerShell 7 (pwsh) is not installed")


@pytest.fixture
def windows(monkeypatch):
    """Pretend to be Windows for logic that consults shell.IS_WINDOWS."""
    monkeypatch.setattr(shell, "IS_WINDOWS", True)


@pytest.fixture
def win_agent(tmp_path, windows):
    def _make(tools=("git",)):
        return shell.AgenticAI("a", "r", "SYS", list(tools), str(tmp_path / "ws"))
    return _make


class TestWindowsTokenizer:
    def test_backslashes_in_paths_survive(self):
        argv, ops = shell._tokenize_command(r"git -C C:\work\repo status", windows=True)
        assert argv == ["git", "-C", r"C:\work\repo", "status"] and not ops

    def test_posix_mode_still_treats_backslash_as_escape(self):
        argv, _ = shell._tokenize_command(r"git -C C:\work\repo status", windows=False)
        assert argv[2] == "C:workrepo"  # documents why Windows needs its own mode

    def test_quoted_path_with_spaces(self):
        argv, _ = shell._tokenize_command(r'"C:\Program Files\App\x.txt" "two words"', windows=True)
        assert argv == [r"C:\Program Files\App\x.txt", "two words"]

    def test_quotes_inside_a_word_are_removed(self):
        argv, _ = shell._tokenize_command('git commit --message="fix: a b" -m \'x y\'', windows=True)
        assert argv == ["git", "commit", "--message=fix: a b", "-m", "x y"]

    @pytest.mark.parametrize("cmd", ["git status && calc", "dir | more", "a ; b", "x > out.txt", "x `y`", "x $(y)"])
    def test_operators_detected(self, cmd):
        assert shell._tokenize_command(cmd, windows=True)[1] is True

    @pytest.mark.parametrize("cmd", ['echo "a && b"', 'echo ";"', "echo 'a | b'", r'git log --format="%h | %s"'])
    def test_quoted_operator_lookalikes_are_plain_text(self, cmd):
        assert shell._tokenize_command(cmd, windows=True)[1] is False

    def test_unbalanced_quote_raises(self):
        with pytest.raises(ValueError):
            shell._tokenize_command('echo "oops', windows=True)

    def test_default_follows_platform_flag(self, windows):
        assert shell._tokenize_command(r"a C:\x")[0] == ["a", r"C:\x"]

    @pytest.mark.parametrize("cmd,expected", [
        ('a"b c"d', ["ab cd"]),
        ('a "" b', ["a", "", "b"]),
        ("  a \t b\n c  ", ["a", "b", "c"]),
        ("", []),
        ("   ", []),
        ('git log --format="%h | %s" -n 1', ["git", "log", "--format=%h | %s", "-n", "1"]),
        ("echo 'it\"s'", ['echo', 'it"s']),
    ])
    def test_splitter_edge_cases(self, cmd, expected):
        argv, ops = shell._tokenize_command(cmd, windows=True)
        assert argv == expected and ops is False

    def test_dollar_paren_and_backtick_and_ampersand_flag_operators_only_when_unquoted(self):
        assert shell._tokenize_command("x $(y)", windows=True)[1] is True
        assert shell._tokenize_command("x `y`", windows=True)[1] is True
        assert shell._tokenize_command("a&b", windows=True)[1] is True
        assert shell._tokenize_command('x "$(y) `z` & ;"', windows=True)[1] is False
        assert shell._tokenize_command("price $5 and $x", windows=True)[1] is False

    def test_hash_is_not_a_comment_on_windows(self):
        assert shell._tokenize_command("git log #12", windows=True)[0] == ["git", "log", "#12"]


class TestProgramNames:
    @pytest.mark.parametrize("raw,canon", [("GIT.EXE", "git"), ("git.cmd", "git"), ("Git", "git"),
                                           ("tool.bat", "tool"), ("a.ps1", "a"), ("foo.bar", "foo.bar")])
    def test_windows_canonical(self, raw, canon):
        assert shell._canonical_binary(raw, windows=True) == canon

    def test_posix_names_are_untouched(self):
        assert shell._canonical_binary("Git.EXE", windows=False) == "Git.EXE"

    @pytest.mark.parametrize("name", ["cmd.exe", "CMD", "PowerShell.EXE", "pwsh", "bash.exe", "wsl", "mshta.exe",
                                      "rundll32", "cscript.exe", "regsvr32"])
    def test_windows_launchers(self, name):
        assert shell._is_launcher(name, windows=True)

    def test_normal_programs_are_not_launchers(self):
        assert not shell._is_launcher("git.exe", windows=True)
        assert not shell._is_launcher("python", windows=True)

    def test_powershell_is_a_launcher_on_every_platform(self):
        assert shell._is_launcher("pwsh", windows=False) and shell._is_launcher("powershell", windows=False)
        assert shell._is_launcher("bash", windows=False)

    def test_windows_only_launchers_do_not_affect_posix(self):
        assert not shell._is_launcher("cmd", windows=False)

    @pytest.mark.parametrize("name", [r"C:\Windows\System32\cmd.exe", r"..\evil.exe", r"\\server\share\x.exe",
                                      "C:cmd.exe", "./x", "a/b"])
    def test_path_parts_detected_on_windows(self, name):
        assert shell._has_path_part(name, windows=True)

    def test_backslash_alone_is_not_a_path_on_posix(self):
        assert not shell._has_path_part(r"a\b", windows=False)
        assert shell._has_path_part("a/b", windows=False)
        assert not shell._has_path_part("git.exe", windows=True)


class TestWindowsAgentExecution:
    @pytest.fixture
    def run_spy(self, monkeypatch):
        calls = []

        class Done:
            returncode, stdout, stderr = 0, "done\n", ""

        monkeypatch.setattr(shell.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)) or Done())
        return calls

    def _which(self, monkeypatch, mapping):
        """mapping: program name -> file NAME; the file is placed in a private 'bin' directory."""
        bindir = os.path.join(str(self._root), "bin")
        resolved = {k: os.path.join(bindir, v) for k, v in mapping.items()}
        self.resolved = resolved
        monkeypatch.setattr(shell.shutil, "which", lambda name, *a, **k: resolved.get(name.lower()))

    @pytest.fixture(autouse=True)
    def _bindir(self, tmp_path):
        self._root = tmp_path
        (tmp_path / "bin").mkdir()

    def test_permission_is_case_and_extension_insensitive_and_runs_the_vetted_path(self, win_agent, monkeypatch, run_spy):
        self._which(monkeypatch, {"git.exe": "git.exe"})
        out = win_agent(("git",)).execute_system_tool(r'GIT.EXE log -n 1 "a b"')
        assert out.strip() == "done"
        argv, kw = run_spy[0]
        assert argv == [self.resolved["git.exe"], "log", "-n", "1", "a b"]
        assert kw["stdin"] == subprocess.DEVNULL

    def test_tool_listed_with_extension_matches_bare_name(self, win_agent, monkeypatch, run_spy):
        self._which(monkeypatch, {"git": "git.exe"})
        assert win_agent(("Git.exe",)).execute_system_tool("git status").strip() == "done"

    def test_unlisted_program_is_denied(self, win_agent, monkeypatch, run_spy):
        self._which(monkeypatch, {"curl": "curl.exe"})
        assert "Permission Denied" in win_agent(("git",)).execute_system_tool("curl http://x")
        assert run_spy == []

    @pytest.mark.parametrize("cmd", ["cmd.exe /c dir", "CMD /c dir", "powershell -c x", "pwsh -c x", "bash.exe -c x",
                                     "wsl ls", "mshta x", "rundll32 x"])
    def test_all_does_not_cover_windows_launchers(self, win_agent, monkeypatch, run_spy, cmd):
        self._which(monkeypatch, {})
        assert "Permission Denied" in win_agent(("all",)).execute_system_tool(cmd)
        assert run_spy == []

    def test_launcher_can_be_granted_explicitly(self, win_agent, monkeypatch, run_spy):
        self._which(monkeypatch, {"cmd": "cmd.exe"})
        assert "Permission Denied" not in win_agent(("cmd",)).execute_system_tool("cmd /c ver")

    @pytest.mark.parametrize("cmd", [r"C:\Windows\System32\cmd.exe /c dir", r"..\evil.exe", r"\\srv\share\x.exe", "C:evil.exe"])
    def test_programs_must_be_bare_names(self, win_agent, run_spy, cmd):
        assert "Path Violation Blocked" in win_agent(("all",)).execute_system_tool(cmd)
        assert run_spy == []

    @pytest.mark.parametrize("found", ["run.bat", "run.cmd", "RUN.PS1", "x.vbs"])
    def test_scripts_and_batch_files_are_refused(self, win_agent, monkeypatch, run_spy, found):
        self._which(monkeypatch, {"run": found})
        out = win_agent(("run",)).execute_system_tool("run arg")
        assert "Permission Denied" in out and "only run .exe/.com" in out
        assert run_spy == []

    def test_program_found_in_workspace_is_refused(self, win_agent, monkeypatch, run_spy, tmp_path):
        agent = win_agent(("tool",))
        self._which(monkeypatch, {"tool": os.path.join(agent.workspace_path, "tool.exe")})
        assert "sits in the workspace or current directory" in agent.execute_system_tool("tool")
        assert run_spy == []

    def test_program_found_in_current_directory_is_refused(self, win_agent, monkeypatch, run_spy, tmp_path):
        here = tmp_path / "here"
        here.mkdir()
        monkeypatch.chdir(here)
        self._which(monkeypatch, {"tool": str(here / "tool.exe")})
        assert "sits in the workspace or current directory" in win_agent(("tool",)).execute_system_tool("tool")

    def test_program_in_a_subfolder_of_cwd_is_allowed(self, win_agent, monkeypatch, run_spy, tmp_path):
        """e.g. an activated virtualenv inside the project: .venv/Scripts/python.exe"""
        here = tmp_path / "here"
        (here / ".venv" / "Scripts").mkdir(parents=True)
        monkeypatch.chdir(here)
        self._which(monkeypatch, {"python": str(here / ".venv" / "Scripts" / "python.exe")})
        assert win_agent(("python",)).execute_system_tool("python --version").strip() == "done"

    def test_posix_path_is_unchanged_by_all_of_this(self, tmp_path, monkeypatch):
        """Off Windows the original behaviour holds: bare argv[0], no extension rules."""
        monkeypatch.setattr(shell, "IS_WINDOWS", False)
        seen = []

        class Done:
            returncode, stdout, stderr = 0, "ok\n", ""

        monkeypatch.setattr(shell.subprocess, "run", lambda argv, **kw: seen.append(argv) or Done())
        agent = shell.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "ws"))
        agent.execute_system_tool("echo hi")
        assert seen == [["echo", "hi"]]

    @requires_posix  # asserts POSIX case-sensitivity first, then simulates Windows
    def test_containment_compare_ignores_case_like_windows(self, tmp_path, monkeypatch):
        agent = shell.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "WS"))
        assert agent._escapes_workspace("../ws/file.txt") is True  # POSIX: different directory
        monkeypatch.setattr(shell.os.path, "normcase", lambda p: p.lower())  # what Windows does
        assert agent._escapes_workspace("../ws/file.txt") is False
        assert agent._escapes_workspace("../elsewhere/file.txt") is True


class TestNativeShellSelection:
    def _set(self, monkeypatch, windows, found, env=None, dotenv=None):
        monkeypatch.setattr(shell, "IS_WINDOWS", windows)
        monkeypatch.setattr(shell.shutil, "which", lambda n, *a, **k: found.get(n))
        if env:
            monkeypatch.setenv("NATIVE_SHELL", env)
        if dotenv:
            shell.ENV_CONFIG["NATIVE_SHELL"] = dotenv

    def test_posix_auto_is_the_system_shell_as_before(self, monkeypatch):
        self._set(monkeypatch, False, {"pwsh": "/usr/bin/pwsh"})
        assert shell.resolve_native_shell()["kind"] == "system"

    def test_windows_auto_prefers_pwsh_then_powershell_then_system(self, monkeypatch):
        self._set(monkeypatch, True, {"pwsh": r"C:\PS7\pwsh.exe", "powershell": r"C:\WP\powershell.exe"})
        assert shell.resolve_native_shell()["kind"] == "pwsh"
        self._set(monkeypatch, True, {"powershell": r"C:\WP\powershell.exe"})
        assert shell.resolve_native_shell()["kind"] == "powershell"
        self._set(monkeypatch, True, {})
        assert shell.resolve_native_shell()["kind"] == "system"

    def test_explicit_choices(self, monkeypatch):
        self._set(monkeypatch, False, {"pwsh": "/p/pwsh", "bash": "/b/bash"}, dotenv="pwsh")
        cfg = shell.resolve_native_shell()
        assert (cfg["kind"], cfg["path"]) == ("pwsh", "/p/pwsh")
        shell.ENV_CONFIG["NATIVE_SHELL"] = "bash"
        assert shell.resolve_native_shell()["kind"] == "bash"
        shell.ENV_CONFIG["NATIVE_SHELL"] = "system"
        assert shell.resolve_native_shell()["kind"] == "system"

    def test_missing_shell_is_an_error_not_a_silent_fallback(self, monkeypatch):
        self._set(monkeypatch, False, {}, dotenv="pwsh")
        cfg = shell.resolve_native_shell()
        assert cfg["kind"] is None and "pwsh" in cfg["error"] and "not found" in cfg["error"]

    def test_unknown_value_falls_back_to_auto_with_a_note(self, monkeypatch):
        self._set(monkeypatch, False, {}, dotenv="zsh")
        cfg = shell.resolve_native_shell()
        assert cfg["kind"] == "system" and "Unknown NATIVE_SHELL 'zsh'" in cfg["note"]

    def test_real_environment_beats_dotenv_and_is_case_insensitive(self, monkeypatch):
        self._set(monkeypatch, False, {"pwsh": "/p/pwsh", "bash": "/b/bash"}, env=" PWSH ", dotenv="bash")
        assert shell.resolve_native_shell()["kind"] == "pwsh"

    def test_blank_setting_means_auto(self, monkeypatch):
        self._set(monkeypatch, False, {}, dotenv="  ")
        assert shell.resolve_native_shell()["kind"] == "system"


class TestNativeShellExecution:
    def test_powershell_argv_is_encoded_so_quoting_cannot_break_it(self):
        script = '''Write-Output "He said 'hi' & $x | `n ; (ok)" ; "ünï ✓"'''
        argv = shell.native_shell_argv("pwsh", "/p/pwsh", script)
        assert argv[:4] == ["/p/pwsh", "-NoLogo", "-NoProfile", "-EncodedCommand"]
        assert base64.b64decode(argv[4]).decode("utf-16-le") == script
        assert len(argv) == 5

    def test_windows_powershell_uses_the_same_flags(self):
        argv = shell.native_shell_argv("powershell", r"C:\w\powershell.exe", "dir")
        assert argv[1:4] == ["-NoLogo", "-NoProfile", "-EncodedCommand"]

    def test_bash_argv(self):
        assert shell.native_shell_argv("bash", "/b/bash", "echo $HOME") == ["/b/bash", "-c", "echo $HOME"]

    def test_system_shell_path_is_exactly_the_old_behaviour(self, monkeypatch):
        monkeypatch.setenv("NATIVE_SHELL", "system")  # "auto" picks PowerShell on Windows
        calls = []
        monkeypatch.setattr(shell.subprocess, "run", lambda *a, **k: calls.append((a, k)))
        shell.run_native_command("echo hi")
        assert calls == [(("echo hi",), {"shell": True})]

    def test_powershell_path_runs_the_encoded_argv_without_a_shell(self, monkeypatch):
        monkeypatch.setattr(shell, "IS_WINDOWS", False)
        monkeypatch.setattr(shell.shutil, "which", lambda n, *a, **k: "/p/pwsh" if n == "pwsh" else None)
        shell.ENV_CONFIG["NATIVE_SHELL"] = "pwsh"
        calls = []
        monkeypatch.setattr(shell.subprocess, "run", lambda *a, **k: calls.append((a, k)))
        shell.run_native_command("Get-Date")
        (argv,), kw = calls[0]
        assert argv[0] == "/p/pwsh" and "shell" not in kw
        assert base64.b64decode(argv[-1]).decode("utf-16-le") == "Get-Date"

    def test_missing_shell_prints_an_error_and_runs_nothing(self, monkeypatch, capsys):
        monkeypatch.setattr(shell.shutil, "which", lambda *a, **k: None)
        shell.ENV_CONFIG["NATIVE_SHELL"] = "pwsh"
        monkeypatch.setattr(shell.subprocess, "run", lambda *a, **k: pytest.fail("must not run"))
        shell.run_native_command("Get-Date")
        assert "was not found on PATH" in capsys.readouterr().err

    def test_status_lines(self, monkeypatch):
        monkeypatch.setattr(shell, "IS_WINDOWS", True)
        monkeypatch.setattr(shell.shutil, "which", lambda n, *a, **k: r"C:\PS7\pwsh.exe" if n == "pwsh" else None)
        text = "\n".join(shell.native_shell_status_lines())
        assert "PowerShell 7+" in text and r"C:\PS7\pwsh.exe" in text
        shell.ENV_CONFIG["NATIVE_SHELL"] = "weird"
        assert "Unknown NATIVE_SHELL" in "\n".join(shell.native_shell_status_lines())
        shell.ENV_CONFIG["NATIVE_SHELL"] = "bash"
        monkeypatch.setattr(shell.shutil, "which", lambda *a, **k: None)
        assert "❌" in "\n".join(shell.native_shell_status_lines())
        shell.ENV_CONFIG["NATIVE_SHELL"] = "system"
        assert "system shell" in "\n".join(shell.native_shell_status_lines())


class TestMainIntegration:
    def test_no_banner_for_the_default_system_shell(self, isolated_cwd, monkeypatch, capsys):
        monkeypatch.setattr(shell, "IS_WINDOWS", False)
        _feed_inputs(monkeypatch, ["exit"])
        shell.main()
        assert "Native commands" not in capsys.readouterr().out

    def test_banner_shown_at_startup_and_on_reload_when_not_system(self, isolated_cwd, monkeypatch, capsys):
        (isolated_cwd / ".env").write_text("NATIVE_SHELL=pwsh\n")
        monkeypatch.setattr(shell.shutil, "which", lambda n, *a, **k: "/p/pwsh" if n == "pwsh" else None)
        _feed_inputs(monkeypatch, ["shell:reload", "exit"])
        shell.main()
        assert capsys.readouterr().out.count("Native commands (typed without @) run in") == 2

    def test_shell_native_command(self, isolated_cwd, monkeypatch, capsys):
        monkeypatch.setenv("NATIVE_SHELL", "system")  # "auto" picks PowerShell on Windows
        _feed_inputs(monkeypatch, ["shell:native", "exit"])
        shell.main()
        assert "system shell" in capsys.readouterr().out

    def test_typed_commands_go_through_run_native_command(self, isolated_cwd, monkeypatch):
        seen = []
        monkeypatch.setattr(shell, "run_native_command", seen.append)
        _feed_inputs(monkeypatch, ["Get-ChildItem | Sort-Object Name", "exit"])
        shell.main()
        assert seen == ["Get-ChildItem | Sort-Object Name"]

    def test_failing_native_command_does_not_kill_the_shell(self, isolated_cwd, monkeypatch, capsys):
        def boom(_):
            raise OSError("cannot start")
        monkeypatch.setattr(shell, "run_native_command", boom)
        _feed_inputs(monkeypatch, ["whatever", "exit"])
        shell.main()
        assert "cannot start" in capsys.readouterr().err


class TestWindowsConsolePrep:
    def test_noop_off_windows(self, monkeypatch):
        monkeypatch.setattr(shell, "IS_WINDOWS", False)
        monkeypatch.setattr(shell.sys, "stdout", object())  # would raise if touched
        shell._prepare_windows_console()

    def test_enables_ansi_and_safe_encoding_on_windows(self, monkeypatch):
        import ctypes
        monkeypatch.setattr(shell, "IS_WINDOWS", True)
        record = {"reconfigure": []}

        class Stream:
            def reconfigure(self, **kw):
                record["reconfigure"].append(kw)

        monkeypatch.setattr(shell.sys, "stdout", Stream())
        monkeypatch.setattr(shell.sys, "stderr", Stream())

        class Kernel32:
            def GetStdHandle(self, which):
                record["handle"] = which
                return 7

            def GetConsoleMode(self, handle, ref):
                ref._obj.value = 0x0003
                return 1

            def SetConsoleMode(self, handle, mode):
                record["mode"] = mode

        class Windll:
            kernel32 = Kernel32()

        monkeypatch.setattr(ctypes, "windll", Windll, raising=False)
        shell._prepare_windows_console()
        assert record["reconfigure"] == [{"errors": "replace"}, {"errors": "replace"}]
        assert record["handle"] == -11 and record["mode"] == 0x0003 | 0x0004

    def test_failures_are_swallowed(self, monkeypatch):
        monkeypatch.setattr(shell, "IS_WINDOWS", True)  # no ctypes.windll on Linux, streams may lack reconfigure
        monkeypatch.setattr(shell.sys, "stdout", object())
        monkeypatch.setattr(shell.sys, "stderr", object())
        shell._prepare_windows_console()

    def test_console_not_attached_leaves_mode_alone(self, monkeypatch):
        import ctypes
        monkeypatch.setattr(shell, "IS_WINDOWS", True)
        calls = []

        class Kernel32:
            def GetStdHandle(self, which):
                return 7

            def GetConsoleMode(self, handle, ref):
                return 0  # e.g. output redirected to a file

            def SetConsoleMode(self, handle, mode):
                calls.append(mode)

        class Windll:
            kernel32 = Kernel32()

        monkeypatch.setattr(ctypes, "windll", Windll, raising=False)
        shell._prepare_windows_console()
        assert calls == []


@needs_pwsh
class TestRealPowerShell:
    """Runs a real pwsh. Child output goes straight to the inherited stdout, hence capfd."""

    @pytest.fixture(autouse=True)
    def _use_pwsh(self, monkeypatch):
        monkeypatch.setenv("NATIVE_SHELL", "pwsh")  # real env var: survives main()'s .env reload

    def test_runs_powershell_syntax(self, capfd):
        shell.run_native_command("Write-Output ('a','b','c' | ForEach-Object { $_.ToUpper() })")
        assert capfd.readouterr().out.split() == ["A", "B", "C"]

    def test_hostile_quoting_arrives_intact(self, capfd):
        shell.run_native_command("Write-Output 'it''s & | ; \"quoted\" $x'")
        assert capfd.readouterr().out.strip() == 'it\'s & | ; "quoted" $x'

    @pytest.mark.skipif(os.name == "nt", reason="encoding of redirected PowerShell output on Windows is not yet verified")
    def test_unicode_round_trips(self, capfd):
        shell.run_native_command("Write-Output 'héllo ✓'")
        assert "héllo ✓" in capfd.readouterr().out

    def test_pipeline_objects_work(self, capfd, tmp_path):
        (tmp_path / "one.txt").write_text("1")
        (tmp_path / "two.log").write_text("2")
        shell.run_native_command(f"Get-ChildItem -LiteralPath '{tmp_path}' -Filter *.txt | Select-Object -ExpandProperty Name")
        assert capfd.readouterr().out.split() == ["one.txt"]

    def test_runs_in_the_shells_current_directory(self, capfd, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        shell.run_native_command("(Get-Location).Path")
        assert os.path.realpath(capfd.readouterr().out.strip()) == os.path.realpath(str(tmp_path))

    def test_a_failing_command_does_not_raise(self, capfd):
        shell.run_native_command("Get-Item /definitely/not/here")
        shell.run_native_command("exit 3")

    def test_whole_shell_session_with_cd_and_powershell(self, isolated_cwd, monkeypatch, capfd):
        sub = isolated_cwd / "sub"
        sub.mkdir()
        (sub / "marker.txt").write_text("x")
        _feed_inputs(monkeypatch, [f"cd '{sub}'", "Get-ChildItem | ForEach-Object Name", "exit"])
        shell.main()
        out = capfd.readouterr().out
        assert "marker.txt" in out and "Native commands (typed without @) run in: PowerShell 7+" in out
