"""
Network policy: the suite and the product never rely on the IANA example domains
(example.com / .net / .org / .example). They are documentation placeholders, not services, and their
operator asks that they not be used for testing or monitoring.

* Tests may only reach loopback (enforced by the autouse `forbid_external_network` fixture).
* The shell refuses to contact those domains at all, so a placeholder pasted from documentation can
  never send a real API key to a server the user does not own.
"""
import pathlib
import re
import socket
import threading

import pytest

import http
import urllib
from agentic_shell import llm as llm_factory, agent as agent_mod, netutil, settings
from conftest import ExternalNetworkBlocked

KEY = "sk-test-secret-1234"
EXAMPLE_HOSTS = ["example.com", "www.example.com", "litellm.example.com", "EXAMPLE.COM", "example.com.",
                 "example.net", "a.b.example.net", "example.org", "api.example.org", "foo.example", "example"]
LOOK_ALIKES = ["notexample.com", "myexample.org", "example.com.evil.test", "example-com.net", "examples.com",
               "llm.test", "localhost", "127.0.0.1", "proxy.internal", "example.co"]


class TestTestSuiteNetworkGuard:
    def test_resolving_an_external_name_is_blocked(self):
        with pytest.raises(ExternalNetworkBlocked):
            socket.getaddrinfo("example.com", 80)

    def test_bytes_hostnames_are_checked_too(self):
        with pytest.raises(ExternalNetworkBlocked):
            socket.getaddrinfo(b"example.org", 80)

    def test_connecting_to_an_external_address_is_blocked_even_without_dns(self):
        with socket.socket() as sock, pytest.raises(ExternalNetworkBlocked):
            sock.connect(("203.0.113.7", 80))  # TEST-NET-3: documentation range, never routed

    def test_the_guard_cannot_be_swallowed_by_the_code_under_test(self):
        assert not issubclass(ExternalNetworkBlocked, Exception)

    def test_loopback_still_works(self):
        server = socket.socket()
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        accepted = []
        thread = threading.Thread(target=lambda: accepted.append(server.accept()[0]), daemon=True)
        thread.start()
        with socket.create_connection(("localhost", server.getsockname()[1]), timeout=3):
            thread.join(3)
        server.close()
        assert accepted

    @pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1", None])
    def test_loopback_names_are_allowed_through(self, host):
        from conftest import _is_loopback
        assert _is_loopback(host)

    @pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="this Python has no AF_UNIX sockets")
    def test_unix_style_connect_addresses_are_not_misjudged(self, tmp_path):
        sock = socket.socket(socket.AF_UNIX)
        with pytest.raises(FileNotFoundError):
            sock.connect(str(tmp_path / "no-such-socket"))
        sock.close()


class TestReservedDocumentationDomains:
    @pytest.mark.parametrize("host", EXAMPLE_HOSTS)
    def test_reserved_names_are_detected(self, host):
        assert netutil.reserved_documentation_host(host)

    @pytest.mark.parametrize("host", LOOK_ALIKES + [None, ""])
    def test_look_alikes_and_real_hosts_are_not(self, host):
        assert not netutil.reserved_documentation_host(host)

    @pytest.fixture
    def no_sockets(self, monkeypatch):
        """Fail the test if the shell so much as constructs a connection object."""
        def boom(*a, **k):
            pytest.fail("a connection was attempted to a reserved documentation domain")
        monkeypatch.setattr(http.client, "HTTPConnection", boom)
        monkeypatch.setattr(http.client, "HTTPSConnection", boom)
        monkeypatch.setattr(urllib.request, "urlopen", boom)

    @pytest.mark.parametrize("url", ["https://example.com/litellm", "http://litellm.example.com:4000/v1/models",
                                     "https://EXAMPLE.org", "https://x.example.net:8443"])
    def test_http_request_refuses_before_any_connection(self, no_sockets, url):
        with pytest.raises(ValueError, match="reserved documentation domain"):
            netutil.http_request("GET", url, {"Authorization": f"Bearer {KEY}"}, None, 1, 1)

    def test_litellm_query_never_sends_the_key_to_example_com(self, no_sockets, tmp_path):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://example.com/litellm", "LITELLM_API_KEY": KEY})
        agent = agent_mod.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "ws"))
        out = agent.query_llm("s", "p")
        assert out.startswith("ERROR_CONFIG") and "reserved documentation domain" in out and KEY not in out

    def test_status_probe_refuses_and_explains(self, no_sockets):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://litellm.example.com:4000", "LITELLM_API_KEY": KEY})
        text = "\n".join(llm_factory.status_lines())
        assert "❌" in text and "reserved documentation domain" in text and KEY not in text

    def test_activate_reports_it_as_an_error_not_as_chat(self, no_sockets, tmp_path, capsys):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://example.net", "LITELLM_API_KEY": KEY})
        agent_mod.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "ws")).activate("hi")
        out = capsys.readouterr().out
        assert "ERROR_CONFIG" in out and "Response" not in out

    def test_native_ollama_path_is_covered_too(self, no_sockets, tmp_path):
        settings.ENV_CONFIG.update({"OLLAMA_HOST": "example.com", "OLLAMA_PORT": "11434"})
        out = agent_mod.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "ws")).query_llm("s", "p")
        assert out.startswith("ERROR_CONFIG") and "OLLAMA_HOST" in out and "reserved documentation domain" in out

    def test_ollama_probe_refuses(self, no_sockets):
        settings.ENV_CONFIG.update({"OLLAMA_HOST": "www.example.org", "OLLAMA_PORT": "11434"})
        assert "reserved documentation domain" in "\n".join(llm_factory.status_lines())

    def test_unparseable_ollama_host_does_not_crash_the_guard(self, tmp_path):
        settings.ENV_CONFIG.update({"OLLAMA_HOST": "[bad", "OLLAMA_PORT": "1"})
        out = agent_mod.AgenticAI("a", "r", "S", ["echo"], str(tmp_path / "ws")).query_llm("s", "p")
        assert not out.startswith("ERROR_CONFIG")  # falls through to the normal error handling

    def test_real_hosts_are_untouched_by_the_guard(self):
        """Look-alikes are still attempted (and, here, stopped only by the test-suite network guard)."""
        with pytest.raises(ExternalNetworkBlocked):
            netutil.http_request("GET", "https://notexample.com/", {}, None, 1, 1)


class TestNoExampleDomainsInTests:
    def test_test_sources_use_reserved_test_names_instead(self):
        """Use `.test` / `.invalid` (RFC 2606) or loopback for fake hosts in tests, never example.*."""
        pattern = re.compile(r"(?<![\w-])(?:[\w-]+\.)*example\.(?:com|net|org)\b", re.IGNORECASE)
        offenders = []
        for path in sorted(pathlib.Path(__file__).parent.glob("*.py")):
            if path.name == pathlib.Path(__file__).name:
                continue  # this file lists them on purpose, as test data for the guard
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if pattern.search(line):
                    offenders.append(f"{path.name}:{number}: {line.strip()[:90]}")
        assert not offenders, "example.* domains in tests:\n" + "\n".join(offenders)
