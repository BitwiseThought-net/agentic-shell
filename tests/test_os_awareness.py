import os

import pytest

from agentic_shell import platform_support as ps
from agentic_shell.sandbox import ToolRunner


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "IS_WINDOWS", True)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    return ToolRunner("dev", ["all"], str(tmp_path / "work"), "./")


def system32(tmp_path, name):
    return os.path.join(str(tmp_path / "Windows"), "System32", name)


@pytest.mark.parametrize("name,arg", [("tree.com", "/F"), ("find.exe", "/c"),
                                      ("findstr.exe", "/N"), ("findstr.exe", "/C:a b")])
def test_listed_switches_allowed(runner, tmp_path, name, arg):
    assert runner._is_windows_switch(system32(tmp_path, name), arg)


@pytest.mark.parametrize("name,arg", [("findstr.exe", "/S"), ("findstr.exe", "/G:x"),
                                      ("tree.com", "/Windows"), ("git.exe", "/F")])
def test_other_slash_arguments_stay_paths(runner, tmp_path, name, arg):
    assert not runner._is_windows_switch(system32(tmp_path, name), arg)


def test_same_name_outside_system32_is_not_trusted(runner, tmp_path):
    assert not runner._is_windows_switch(str(tmp_path / "other" / "find.exe"), "/c")


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin"])
def test_prompt_names_detected_os(system, monkeypatch):
    from types import SimpleNamespace
    from agentic_shell import agent

    monkeypatch.setattr(agent.platform, "system", lambda: system)
    stub = SimpleNamespace(system_prompt="", refinements="", self_update=False, can_remember=False,
                           tools=["all"], max_steps=10, recall_limit=0, workspace_path=".",
                           recent_actions=lambda: [])
    cls = next(c for c in vars(agent).values()
               if isinstance(c, type) and "_build_system_prompt" in vars(c))
    assert f"Commands run on {system}," in cls._build_system_prompt(stub)
