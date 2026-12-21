"""
Tests for the LLM backends: local Ollama (default) and a local or remote LiteLLM proxy.

The LiteLLM tests talk to a real HTTP server on 127.0.0.1 so the actual wire format
(path, headers, JSON body, timeouts) is exercised, not just mocked.
"""
import http.client
import http.server
import json
import os
import threading
import time

import pytest

import shell
from test_shell_main import _feed_inputs
from _markers import requires_posix

KEY = "sk-test-secret-1234"


class FakeLLMServer:
    """Scriptable OpenAI/LiteLLM-style server. Queue replies with .reply(); defaults to a 200 completion."""

    def __init__(self):
        self.requests = []
        self.queue = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                outer.requests.append({
                    "method": self.command, "path": self.path, "headers": dict(self.headers),
                    "body": json.loads(raw) if raw else None,
                })
                status, body, delay = outer.queue.pop(0) if outer.queue else outer.default(self.path)
                time.sleep(delay)
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def default(self, path):
        if path.endswith("/models"):
            return 200, {"data": [{"id": "my-model"}, {"id": "other"}]}, 0
        if path.endswith("/api/tags"):
            return 200, {"models": [{"name": "llama3:latest"}]}, 0
        return 200, completion("hello"), 0

    def reply(self, status=200, body=None, delay=0):
        self.queue.append((status, body if body is not None else completion("hi"), delay))

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def completion(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


@pytest.fixture
def server():
    fake = FakeLLMServer()
    yield fake
    fake.close()


@pytest.fixture
def litellm(server):
    """Configures the shell for LiteLLM against the fake server."""
    shell.ENV_CONFIG.update({"LITELLM_BASE_URL": server.url, "LITELLM_API_KEY": KEY, "LITELLM_MODEL": "my-model"})
    return server


@pytest.fixture
def agent(tmp_path):
    def _make(**kw):
        return shell.AgenticAI("a", "r", "SYS", kw.pop("tools", ["echo"]), str(tmp_path / "ws"), **kw)
    return _make


class TestProviderSelection:
    def test_default_is_local_ollama(self):
        cfg = shell.resolve_llm_settings()
        assert cfg["provider"] == "ollama" and cfg["provider_note"] == ""

    def test_base_url_alone_selects_litellm(self):
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = "https://llm.example.com:4000"
        assert shell.resolve_llm_settings()["provider"] == "litellm"

    def test_explicit_provider_overrides_autodetect(self):
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://x", "LLM_PROVIDER": "ollama"})
        assert shell.resolve_llm_settings()["provider"] == "ollama"
        shell.ENV_CONFIG.update({"LLM_PROVIDER": "LiteLLM "})
        assert shell.resolve_llm_settings()["provider"] == "litellm"

    def test_unknown_provider_is_autodetected_with_a_note(self):
        shell.ENV_CONFIG["LLM_PROVIDER"] = "openai"
        cfg = shell.resolve_llm_settings()
        assert cfg["provider"] == "ollama" and "Unknown LLM_PROVIDER 'openai'" in cfg["provider_note"]

    @pytest.mark.parametrize("raw,expected", [
        ("https://h:4000", "https://h:4000"), ("https://h:4000/", "https://h:4000"),
        ("https://h:4000/v1", "https://h:4000"), ("https://h:4000/v1/", "https://h:4000"),
        ("https://h/litellm/v1", "https://h/litellm"), ("  https://h  ", "https://h"), ("", ""),
    ])
    def test_base_url_normalization(self, raw, expected):
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = raw
        assert shell.resolve_llm_settings()["base_url"] == expected

    def test_defaults_match_the_reference_project(self):
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = "https://h"
        cfg = shell.resolve_llm_settings()
        assert (cfg["timeout"], cfg["max_tokens"], cfg["num_ctx"], cfg["keep_alive"]) == (550.0, 10000, 16384, "30m")

    def test_model_falls_back_to_ollama_model_then_overridden(self):
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://h", "OLLAMA_MODEL": "mistral"})
        assert shell.resolve_llm_settings()["model"] == "mistral"
        shell.ENV_CONFIG["LITELLM_MODEL"] = "gpt-x"
        assert shell.resolve_llm_settings()["model"] == "gpt-x"

    def test_invalid_numbers_fall_back_to_defaults(self):
        shell.ENV_CONFIG.update({"LITELLM_TIMEOUT": "soon", "LITELLM_MAX_TOKENS": "lots", "OLLAMA_NUM_CTX": "big"})
        cfg = shell.resolve_llm_settings()
        assert (cfg["timeout"], cfg["max_tokens"], cfg["num_ctx"]) == (550.0, 10000, 16384)

    def test_real_environment_overrides_dotenv_and_empty_env_is_ignored(self, monkeypatch):
        shell.ENV_CONFIG.update({"LITELLM_API_KEY": "from-file", "LITELLM_BASE_URL": "https://file"})
        monkeypatch.setenv("LITELLM_API_KEY", "from-env")
        monkeypatch.setenv("LITELLM_BASE_URL", "   ")
        cfg = shell.resolve_llm_settings()
        assert cfg["api_key"] == "from-env" and cfg["base_url"] == "https://file"

    def test_agent_adopts_litellm_model_and_timeout_but_ollama_is_unchanged(self, agent):
        shell.ENV_CONFIG.update({"OLLAMA_MODEL": "llama3", "LITELLM_MODEL": "gw-model", "LITELLM_TIMEOUT": "42"})
        assert (agent().model, agent().timeout) == ("llama3", shell.DEFAULT_OLLAMA_TIMEOUT)
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = "https://h"
        a = agent()
        assert (a.model, a.timeout) == ("gw-model", 42.0)


class TestLiteLLMRequests:
    def test_request_follows_the_reference_wire_contract(self, litellm, agent):
        shell.ENV_CONFIG.update({"LITELLM_MAX_TOKENS": "321", "OLLAMA_NUM_CTX": "2048", "LITELLM_KEEP_ALIVE": "5m"})
        out = agent().query_llm("be brief", "hello?")
        assert out == "hello"
        req = litellm.requests[0]
        assert (req["method"], req["path"]) == ("POST", "/v1/chat/completions")
        assert req["headers"]["Authorization"] == f"Bearer {KEY}"
        assert req["headers"]["Content-Type"] == "application/json"
        assert req["body"] == {
            "model": "my-model",
            "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello?"}],
            "max_tokens": 321, "temperature": 0.3, "options": {"num_ctx": 2048}, "keep_alive": "5m",
        }

    @pytest.mark.parametrize("suffix,prefix", [("", ""), ("/", ""), ("/v1", ""), ("/v1/", "")])
    def test_base_url_forms_all_reach_v1_chat_completions(self, litellm, agent, suffix, prefix):
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = litellm.url + suffix
        agent().query_llm("s", "p")
        assert litellm.requests[0]["path"] == "/v1/chat/completions"

    def test_path_prefix_is_preserved(self, litellm, agent):
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = litellm.url + "/litellm/v1"
        agent().query_llm("s", "p")
        assert litellm.requests[0]["path"] == "/litellm/v1/chat/completions"

    def test_content_is_stripped_and_null_content_is_empty(self, litellm, agent):
        litellm.reply(body=completion("  padded \n"))
        litellm.reply(body=completion(None))
        a = agent()
        assert a.query_llm("s", "p") == "padded"
        assert a.query_llm("s", "p") == ""

    def test_non_string_content_is_stringified(self, litellm, agent):
        litellm.reply(body=completion(["part"]))
        assert agent().query_llm("s", "p") == "['part']"

    @pytest.mark.parametrize("body", [b"not json", {"choices": []}, {"nope": 1}, {"choices": [{}]}, [1]])
    def test_malformed_success_bodies_are_parsing_errors(self, litellm, agent, body):
        litellm.reply(body=body)
        assert agent().query_llm("s", "p").startswith("ERROR_PARSING")

    def test_400_retries_once_without_ollama_only_parameters(self, litellm, agent):
        litellm.reply(400, {"error": {"message": "Unknown parameter: options"}})
        litellm.reply(200, completion("recovered"))
        assert agent().query_llm("s", "p") == "recovered"
        first, second = (r["body"] for r in litellm.requests)
        assert "options" in first and "keep_alive" in first
        assert "options" not in second and "keep_alive" not in second

    def test_persistent_400_is_reported_after_a_single_retry(self, litellm, agent):
        litellm.reply(400, {"error": {"message": "bad request"}})
        litellm.reply(400, {"error": {"message": "still bad"}})
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_HTTP") and "HTTP 400" in out and "still bad" in out
        assert len(litellm.requests) == 2

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_failures(self, litellm, agent, status):
        litellm.reply(status, {"error": {"message": f"Invalid key. Received API Key = {KEY}"}})
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_AUTH") and str(status) in out and KEY not in out

    def test_server_error_message_is_extracted_and_key_redacted(self, litellm, agent):
        litellm.reply(500, {"error": {"message": f"upstream exploded for {KEY}"}})
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_HTTP") and "HTTP 500" in out and "upstream exploded" in out
        assert KEY not in out and "***" in out

    @pytest.mark.parametrize("body,expect", [
        ({"detail": "model not found"}, "model not found"),
        ({"message": "plain message"}, "plain message"),
        ({"error": "string error"}, "string error"),
        (b"<html>Bad Gateway</html>", "Bad Gateway"),
        ({"error": {"message": "x" * 600}}, "…"),
    ])
    def test_various_error_body_shapes(self, litellm, agent, body, expect):
        litellm.reply(502, body)
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_HTTP") and expect in out and len(out) < 600

    def test_rate_limit_is_reported(self, litellm, agent):
        litellm.reply(429, {"error": {"message": "slow down"}})
        out = agent().query_llm("s", "p")
        assert "HTTP 429" in out and "slow down" in out

    def test_redirect_gets_an_https_hint(self, litellm, agent):
        litellm.reply(301, {})
        assert "https://" in agent().query_llm("s", "p")

    def test_unreachable_server(self, agent, server):
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": server.url, "LITELLM_API_KEY": KEY})
        a = agent()
        server.close()
        out = a.query_llm("s", "p")
        assert out.startswith("ERROR_CONNECTION_FAILED") and KEY not in out

    def test_read_timeout(self, litellm, agent):
        shell.ENV_CONFIG["LITELLM_TIMEOUT"] = "0.3"
        litellm.reply(200, completion("late"), delay=1.5)
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_TIMEOUT") and "0.3s" in out

    def test_missing_configuration(self, agent):
        shell.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        assert agent().query_llm("s", "p").startswith("ERROR_CONFIG")
        shell.ENV_CONFIG["LITELLM_BASE_URL"] = "https://h"
        assert agent().query_llm("s", "p").startswith("ERROR_CONFIG")

    @pytest.mark.parametrize("bad", ["litellm.example.com:4000", "ftp://h", "http://", "http://h:notaport"])
    def test_invalid_base_url(self, agent, bad):
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": bad, "LITELLM_API_KEY": KEY})
        out = agent().query_llm("s", "p")
        assert out.startswith("ERROR_CONFIG") and "invalid" in out

    def test_ollama_provider_still_uses_the_native_api(self, agent, monkeypatch):
        a = agent()
        monkeypatch.setattr(a, "query_ollama", lambda s, p: "from-ollama")
        monkeypatch.setattr(a, "query_litellm", lambda s, p: pytest.fail("must not be called"))
        assert a.query_llm("s", "p") == "from-ollama"


class TestTransport:
    def test_keepalive_options_include_so_keepalive(self):
        assert (shell.socket.SOL_SOCKET, shell.socket.SO_KEEPALIVE, 1) in shell._keepalive_socket_options()

    def test_https_uses_tls_connection_default_port_and_tolerates_sockopt_errors(self, monkeypatch):
        seen = {}

        class FakeSock:
            def setsockopt(self, *a):
                raise OSError("unsupported")

            def settimeout(self, t):
                seen["read_timeout"] = t

        class FakeResponse:
            status = 200

            def read(self):
                return b'{"ok": true}'

        class FakeConn:
            def __init__(self, host, port, timeout):
                seen.update(host=host, port=port, connect_timeout=timeout)
                self.sock = FakeSock()

            def connect(self):
                pass

            def request(self, method, target, body, headers):
                seen.update(method=method, target=target, headers=headers, body=body)

            def getresponse(self):
                return FakeResponse()

            def close(self):
                seen["closed"] = True

        monkeypatch.setattr(shell.http.client, "HTTPSConnection", FakeConn)
        status, text = shell._http_request("POST", "https://llm.example.com/p?q=1", {"X": "y"}, {"a": 1}, 3, 9)
        assert (status, text) == (200, '{"ok": true}')
        assert seen["host"] == "llm.example.com" and seen["port"] == 443
        assert (seen["connect_timeout"], seen["read_timeout"]) == (3, 9)
        assert seen["target"] == "/p?q=1" and seen["headers"]["Content-Type"] == "application/json"
        assert json.loads(seen["body"]) == {"a": 1} and seen["closed"]

    def test_get_sends_no_body_and_empty_path_becomes_slash(self, server):
        status, _ = shell._http_request("GET", server.url, {}, None, 3, 3)
        assert status == 200 and server.requests[0]["path"] == "/" and server.requests[0]["body"] is None


class TestActivateWithLiteLLM:
    @requires_posix
    def test_agent_runs_a_command_returned_by_the_proxy(self, litellm, agent, capsys):
        litellm.reply(body=completion('```json\n{"execute": "echo from-proxy"}\n```'))
        agent().activate("do it")
        out = capsys.readouterr().out
        assert "from-proxy" in out and "my-model" in out  # banner names the LiteLLM model

    @pytest.mark.parametrize("status,prefix", [(401, "ERROR_AUTH"), (500, "ERROR_HTTP")])
    def test_proxy_errors_are_shown_as_errors_not_chat_text(self, litellm, agent, capsys, status, prefix):
        litellm.reply(status, {"error": {"message": "nope"}})
        agent().activate("hi")
        out = capsys.readouterr().out
        assert prefix in out and "Response" not in out

    def test_config_error_is_shown_as_an_error(self, agent, capsys):
        shell.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        agent().activate("hi")
        out = capsys.readouterr().out
        assert "ERROR_CONFIG" in out and "Response" not in out

    @requires_posix
    def test_api_key_never_reaches_output_prompt_or_memory_log(self, litellm, tmp_path, capsys):
        litellm.reply(401, {"error": {"message": f"bad key {KEY}"}})
        litellm.reply(body=completion('{"execute": "echo ok"}'))
        a = shell.AgenticAI("a", "r", "SYS", ["echo"], str(tmp_path / "ws"),
                            memory_dir=str(tmp_path / "mem"), log_to_memory=True)
        a.activate("one")
        a.activate("two")
        everything = capsys.readouterr().out + json.dumps([r["body"] for r in litellm.requests])
        everything += (tmp_path / "mem" / "agent_log" / "a.md").read_text()
        assert KEY not in everything


class TestStatusAndPreflight:
    def test_litellm_ok_and_model_listed(self, litellm):
        text = "\n".join(shell.llm_status_lines())
        assert "LiteLLM proxy" in text and "reachable (HTTP 200)" in text and "not in the proxy" not in text
        assert KEY not in text and "API key  : set" in text
        assert litellm.requests[0]["path"] == "/v1/models"
        assert litellm.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"

    def test_warns_when_model_not_listed(self, litellm):
        shell.ENV_CONFIG["LITELLM_MODEL"] = "ghost"
        assert "Model 'ghost' is not in the proxy" in "\n".join(shell.llm_status_lines())

    def test_unexpected_models_shape_is_tolerated(self, litellm):
        litellm.reply(200, {"weird": True})
        text = "\n".join(shell.llm_status_lines())
        assert "reachable" in text and "not in the proxy" not in text

    def test_models_list_ignores_malformed_entries(self):
        assert shell._models_listed('{"data": [{"id": "a"}, 5, {"x": 1}]}') == ["a"]

    def test_rejected_key(self, litellm):
        litellm.reply(401, {"error": {"message": "no"}})
        text = "\n".join(shell.llm_status_lines())
        assert "❌" in text and "rejected the API key" in text

    def test_unreachable(self, litellm):
        litellm.close()
        text = "\n".join(shell.llm_status_lines())
        assert "Cannot reach LiteLLM" in text and KEY not in text

    def test_invalid_url(self):
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": "not-a-url", "LITELLM_API_KEY": KEY})
        assert "invalid" in "\n".join(shell.llm_status_lines())

    def test_incomplete_config_is_explained_without_network(self):
        shell.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        text = "\n".join(shell.llm_status_lines())
        assert "NOT SET" in text and "must both be set" in text

    def test_check_false_makes_no_request(self, litellm):
        shell.llm_status_lines(check=False)
        assert litellm.requests == []

    def test_base_url_credentials_are_never_displayed(self):
        # Deliberately fake credentials: this test proves they are stripped from output.
        shell.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://user:hunter2@h.example.com:4000/x", "LITELLM_API_KEY": KEY})  # trufflehog:ignore
        text = "\n".join(shell.llm_status_lines(check=False))
        assert "hunter2" not in text and "https://h.example.com:4000/x" in text

    def test_display_url_handles_garbage(self):
        assert shell._display_url("not a url") == "not a url"
        assert shell._display_url("http://h:bad") == "http://h:bad"

    def test_unknown_provider_note_is_shown(self):
        shell.ENV_CONFIG["LLM_PROVIDER"] = "nonsense"
        assert "Unknown LLM_PROVIDER" in shell.llm_status_lines(check=False)[0]

    def test_local_ollama_status_reachable_and_model_pulled(self, server):
        shell.ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port), "OLLAMA_MODEL": "llama3"})
        text = "\n".join(shell.llm_status_lines())
        assert "local Ollama" in text and "reachable" in text and "not pulled" not in text

    def test_local_ollama_model_missing(self, server):
        shell.ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port), "OLLAMA_MODEL": "qwen"})
        assert "ollama pull qwen" in "\n".join(shell.llm_status_lines())

    def test_local_ollama_odd_tags_body_and_http_error(self, server):
        shell.ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port)})
        server.reply(200, {"unexpected": 1})
        assert "reachable" in "\n".join(shell.llm_status_lines())
        server.reply(500, {})
        assert "HTTP 500" in "\n".join(shell.llm_status_lines())

    def test_local_ollama_not_running(self, server):
        shell.ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port)})
        server.close()
        assert "ollama serve" in "\n".join(shell.llm_status_lines())

    def test_local_ollama_invalid_host(self):
        shell.ENV_CONFIG.update({"OLLAMA_HOST": "bad host name", "OLLAMA_PORT": "x"})
        text = "\n".join(shell.llm_status_lines())
        assert "❌" in text


class TestShellIntegration:
    def test_shell_llm_command_prints_status(self, isolated_cwd, monkeypatch, capsys):
        monkeypatch.setattr(shell, "llm_status_lines", lambda check=True: ["STATUS-LINE"])
        _feed_inputs(monkeypatch, ["shell:llm", "exit"])
        shell.main()
        assert "STATUS-LINE" in capsys.readouterr().out

    def test_no_startup_probe_for_local_ollama(self, isolated_cwd, monkeypatch, capsys):
        monkeypatch.setattr(shell, "llm_status_lines", lambda check=True: ["STATUS-LINE"])
        _feed_inputs(monkeypatch, ["exit"])
        shell.main()
        assert "STATUS-LINE" not in capsys.readouterr().out

    @requires_posix
    def test_startup_and_reload_probe_litellm(self, isolated_cwd, monkeypatch, capsys):
        (isolated_cwd / ".env").write_text("LITELLM_BASE_URL=https://h\nLITELLM_API_KEY=k\n")
        os.chmod(isolated_cwd / ".env", 0o600)
        monkeypatch.setattr(shell, "llm_status_lines", lambda check=True: ["STATUS-LINE"])
        _feed_inputs(monkeypatch, ["shell:reload", "exit"])
        shell.main()
        assert capsys.readouterr().out.count("STATUS-LINE") == 2

    @requires_posix
    def test_world_readable_env_with_key_triggers_warning(self, isolated_cwd, capsys):
        path = isolated_cwd / ".env"
        path.write_text("LITELLM_API_KEY=abc\n")
        os.chmod(path, 0o644)
        shell.load_env_config(str(path))
        assert "chmod 600" in capsys.readouterr().out

    @requires_posix
    def test_private_env_or_env_without_key_is_silent(self, isolated_cwd, capsys):
        path = isolated_cwd / ".env"
        path.write_text("LITELLM_API_KEY=abc\n")
        os.chmod(path, 0o600)
        shell.load_env_config(str(path))
        path.write_text("OLLAMA_MODEL=x\n")
        os.chmod(path, 0o644)
        shell.load_env_config(str(path))
        assert "chmod" not in capsys.readouterr().out
