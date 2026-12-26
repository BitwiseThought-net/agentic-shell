"""Guards against source files that git would silently refuse to track.

A `memory/` rule in .gitignore (meant for runtime data) once hid a source folder of the same name, so a
whole subsystem would never have been committed. This checks every source file against the repository's
real ignore rules (skipped when git or a checkout is not available)."""
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIRS = ("agentic_shell", "plugins", "tests", ".github")
SOURCE_FILES = ("shell.py", "help_manager.py", "README.md", ".env.template", "requirements-dev.txt", "agents.json")

pytestmark = pytest.mark.skipif(shutil.which("git") is None or not os.path.isdir(os.path.join(ROOT, ".git")),
                                reason="needs git and a git checkout")


def source_files():
    for name in SOURCE_FILES:
        if os.path.exists(os.path.join(ROOT, name)):
            yield name
    for folder in SOURCE_DIRS:
        for base, dirs, files in os.walk(os.path.join(ROOT, folder)):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache")]
            for file in files:
                if not file.endswith((".pyc", ".pyo")):
                    yield os.path.relpath(os.path.join(base, file), ROOT).replace(os.sep, "/")


def test_no_source_file_is_ignored_by_git():
    files = sorted(set(source_files()))
    result = subprocess.run(["git", "check-ignore", "--stdin"], input="\n".join(files), cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode in (0, 1), result.stderr
    ignored = [line for line in result.stdout.splitlines() if line.strip()]
    assert not ignored, "git would silently skip these source files (check .gitignore): " + ", ".join(ignored)


def test_the_two_provider_folders_exist_and_are_visible_to_git():
    for folder in ("plugins/llm", "plugins/agent_memory", "agentic_shell/llm", "agentic_shell/agent_memory"):
        assert os.path.isdir(os.path.join(ROOT, folder)), folder
        probe = subprocess.run(["git", "check-ignore", "-q", f"{folder}/x.py"], cwd=ROOT)
        assert probe.returncode == 1, f"{folder} is matched by an ignore rule"
