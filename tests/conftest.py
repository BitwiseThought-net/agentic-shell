"""
Shared fixtures for the test suite.

`shell.py` keeps its runtime state (`ENV_CONFIG`, `AI_AGENTS`) in
module-level globals rather than passing them around explicitly. That's
convenient for a small interactive script, but it means state can leak
between tests unless we reset it. The fixtures below take care of that,
plus a couple of other cross-cutting concerns (isolating the working
directory, making sure `AgenticAI` never actually calls out to a
subprocess or network in tests that don't mean to).
"""
import os
import sys

import pytest

# Make the project root importable regardless of where pytest is invoked from.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import shell  # noqa: E402


@pytest.fixture
def isolated_cwd(tmp_path, monkeypatch):
    """
    Runs a test inside an empty temp directory and chdir's into it.

    `load_env_config` and `load_agent_team` both resolve their default
    filenames (`.env`, `agents.json`) relative to the process's current
    working directory, and `AgenticAI` resolves relative workspace paths
    the same way. Isolating cwd per-test keeps tests from reading/writing
    real repo files or bleeding state into each other.
    """
    monkeypatch.chdir(tmp_path)
    return tmp_path


class ExternalNetworkBlocked(BaseException):
    """Raised when a test tries to reach a non-loopback host.

    Deliberately a BaseException so no `except Exception` / `except OSError` in the code under test can
    swallow it and let a test pass while silently depending on an outside server."""


def _is_loopback(host):
    import ipaddress
    if host is None or host in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def forbid_external_network(monkeypatch):
    """Tests may only talk to loopback (their own fake servers). Anything else is a bug.

    This keeps the suite from relying on third-party servers (e.g. the IANA example domains,
    which are documentation placeholders, not services, and must not be used for testing)."""
    import socket
    real_getaddrinfo = socket.getaddrinfo
    real_connect = socket.socket.connect

    def guarded_getaddrinfo(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if isinstance(name, str) and name and not _is_loopback(name):
            raise ExternalNetworkBlocked(f"test tried to resolve external host {name!r}")
        return real_getaddrinfo(host, *args, **kwargs)

    def guarded_connect(self, address):
        if isinstance(address, tuple) and not _is_loopback(address[0]):
            raise ExternalNetworkBlocked(f"test tried to connect to external address {address[0]!r}")
        return real_connect(self, address)

    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.setattr(socket.socket, "connect", guarded_connect)


@pytest.fixture(autouse=True)
def hermetic_llm_environment(monkeypatch):
    """A developer's real LITELLM_* / LLM_PROVIDER variables must never leak into (or be hit by) tests."""
    for key in shell.LLM_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def reset_shell_globals():
    """
    Snapshots and restores shell.py's module-level mutable globals so that
    one test populating ENV_CONFIG or AI_AGENTS can never affect another.
    """
    original_env = dict(shell.ENV_CONFIG)
    original_agents = dict(shell.AI_AGENTS)
    yield
    shell.ENV_CONFIG.clear()
    shell.ENV_CONFIG.update(original_env)
    shell.AI_AGENTS.clear()
    shell.AI_AGENTS.update(original_agents)


@pytest.fixture
def make_agent(tmp_path):
    """
    Factory for building an AgenticAI instance with a workspace rooted
    inside the test's tmp_path, so sandboxed command execution never
    touches anything outside of it.
    """
    def _make(name="agent", role="tester", system_prompt="You are a test agent.",
              tools=None, working_directory=None):
        workdir = working_directory or str(tmp_path / "workspace")
        return shell.AgenticAI(
            name=name,
            role=role,
            system_prompt=system_prompt,
            tools=tools if tools is not None else ["all"],
            working_directory=workdir,
        )
    return _make
