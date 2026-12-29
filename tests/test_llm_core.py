"""LLM factory, the shared OpenAI-compatible engine (exercised through LiteLLM), local Ollama, status probes
and the HTTP helper. Everything talks to a fake server on 127.0.0.1."""
import http.client
import json
import os
import socket

import pytest

from agentic_shell import agent as agent_mod, llm as llm_factory, netutil, settings
from agentic_shell.llm.base import LLMProvider, OpenAICompatibleProvider, ProviderConfig, UnavailableProvider
from fake_servers import completion

KEY = "sk-test-secret-1234"


@pytest.fixture
def litellm(server):
    settings.ENV_CONFIG.update({"LITELLM_BASE_URL": server.url, "LITELLM_API_KEY": KEY, "LITELLM_MODEL": "my-model"})
    return server


@pytest.fixture
def make_agent(tmp_path):
    def _make(**kw):
        return agent_mod.AgenticAI("a", "r", "SYS", kw.pop("tools", ["echo"]), str(tmp_path / "ws"), **kw)
    return _make


def make(spec=None):
    return llm_factory.create_provider(spec)


class TestProviderSelection:
    def test_default_is_local_ollama(self):
        assert make().name == "ollama" and make().selection_note == ""

    def test_base_url_alone_selects_litellm(self):
        settings.ENV_CONFIG["LITELLM_BASE_URL"] = "https://llm.test:4000"
        assert make().name == "litellm"

    def test_explicit_provider_overrides_autodetect_and_is_case_insensitive(self):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://x.test", "LLM_PROVIDER": "ollama"})
        assert make().name == "ollama"
        settings.ENV_CONFIG["LLM_PROVIDER"] = " LiteLLM "
        assert make().name == "litellm"

    def test_any_registered_provider_can_be_the_default(self):
        settings.ENV_CONFIG["LLM_PROVIDER"] = "openai"
        assert make().name == "openai"

    def test_unknown_default_falls_back_with_a_note(self):
        settings.ENV_CONFIG["LLM_PROVIDER"] = "nonsense"
        provider = make()
        assert provider.name == "ollama" and "Unknown LLM_PROVIDER 'nonsense'" in provider.selection_note
        assert "Unknown LLM_PROVIDER" in llm_factory.status_lines(check=False)[0]

    def test_real_environment_beats_dotenv_and_blank_env_is_ignored(self, monkeypatch):
        settings.ENV_CONFIG.update({"LITELLM_API_KEY": "from-file", "LITELLM_BASE_URL": "https://file.test"})
        monkeypatch.setenv("LITELLM_API_KEY", "from-env")
        monkeypatch.setenv("LITELLM_BASE_URL", "   ")
        provider = make()
        assert provider.api_key == "from-env" and provider.base == "https://file.test"

    def test_spec_forms(self):
        assert llm_factory.parse_spec("OpenAI")[:2] == ("openai", {})
        name, options, note = llm_factory.parse_spec({"provider": "openai", "model": "m", "options": {"timeout": 5, "model": "x"}})
        assert name == "openai" and options == {"model": "m", "timeout": 5} and note == ""
        name, options, _ = llm_factory.parse_spec({"model": "only-options"})
        assert name == "ollama" and options == {"model": "only-options"}
        assert llm_factory.parse_spec(42)[2] == "Ignored invalid llm setting 42."
        for empty in (None, "", {}):
            assert llm_factory.parse_spec(empty)[0] == "ollama"

    def test_unknown_provider_name_becomes_an_unavailable_provider(self):
        provider = make("does-not-exist")
        assert isinstance(provider, UnavailableProvider)
        text = provider.complete("s", "p")
        assert text.startswith("ERROR_CONFIG") and "does-not-exist" in text and "openai" in text
        assert provider.status_lines()[0].startswith("❌")

    def test_missing_pip_package_is_reported_not_raised(self, monkeypatch):
        class NeedsPackage(LLMProvider):
            name = "needs-pkg"
            requires = ("definitely_not_installed_pkg",)

            def complete(self, system_prompt, user_prompt):
                return "never"
        monkeypatch.setitem(llm_factory.registry.providers, "needs-pkg", NeedsPackage)
        out = make("needs-pkg").complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "definitely_not_installed_pkg" in out

    def test_provider_that_crashes_on_start_is_contained(self, monkeypatch):
        class Boom(LLMProvider):
            name = "boom"

            def setup(self):
                raise RuntimeError("kaput")

            def complete(self, system_prompt, user_prompt):
                return "never"
        monkeypatch.setitem(llm_factory.registry.providers, "boom", Boom)
        assert "failed to start: RuntimeError: kaput" in make("boom").complete("s", "p")

    def test_agent_uses_its_own_llm_setting(self, make_agent, server):
        settings.ENV_CONFIG.update({"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": server.url + "/v1"})
        agent = make_agent(llm={"provider": "openai", "model": "gpt-x"})
        assert agent.llm.name == "openai" and agent.model == "gpt-x"
        assert agent.query_llm("s", "p") == "hello"
        assert make_agent().llm.name == "ollama"

    def test_describe_plugins_lists_every_provider(self):
        text = "\n".join(llm_factory.describe_plugins())
        for name in ("ollama", "litellm", "openai", "anthropic", "gemini", "mistral", "xai", "openrouter", "together",
                     "groq", "fireworks", "azure", "bedrock"):
            assert name in text
        assert "[local]" in text and "[remote]" in text

    def test_describe_plugins_shows_unavailable_providers_and_load_errors(self, monkeypatch):
        class NeedsPackage(LLMProvider):
            name = "needs-pkg"
            label = "Needs"
            requires = ("definitely_not_installed_pkg",)

            def complete(self, system_prompt, user_prompt):
                return ""
        monkeypatch.setitem(llm_factory.registry.providers, "needs-pkg", NeedsPackage)
        monkeypatch.setattr(llm_factory.registry, "errors", [("/x/llm-bad.py", "SyntaxError: nope")])
        text = "\n".join(llm_factory.describe_plugins())
        assert "⚠️ needs-pkg" in text and "missing pip package" in text and "❌ /x/llm-bad.py: SyntaxError" in text


class TestLiteLLMRequests:
    def test_request_follows_the_reference_wire_contract(self, litellm):
        settings.ENV_CONFIG.update({"LITELLM_MAX_TOKENS": "321", "OLLAMA_NUM_CTX": "2048", "LITELLM_KEEP_ALIVE": "5m"})
        assert make().complete("be brief", "hello?") == "hello"
        req = litellm.requests[0]
        assert (req["method"], req["path"]) == ("POST", "/v1/chat/completions")
        assert req["headers"]["Authorization"] == f"Bearer {KEY}"
        assert req["headers"]["Content-Type"] == "application/json"
        assert req["body"] == {
            "model": "my-model",
            "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello?"}],
            "max_tokens": 321, "temperature": 0.3, "options": {"num_ctx": 2048}, "keep_alive": "5m",
        }

    @pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/"])
    def test_base_url_forms_all_reach_v1_chat_completions(self, litellm, suffix):
        settings.ENV_CONFIG["LITELLM_BASE_URL"] = litellm.url + suffix
        make().complete("s", "p")
        assert litellm.requests[0]["path"] == "/v1/chat/completions"

    def test_path_prefix_is_preserved(self, litellm):
        settings.ENV_CONFIG["LITELLM_BASE_URL"] = litellm.url + "/litellm/v1"
        make().complete("s", "p")
        assert litellm.requests[0]["path"] == "/litellm/v1/chat/completions"

    def test_defaults_match_the_reference_project(self):
        settings.ENV_CONFIG["LITELLM_BASE_URL"] = "https://h.test"
        p = make()
        assert (p.timeout, p.max_tokens, p.num_ctx, p.keep_alive) == (550.0, 10000, 16384, "30m")

    def test_model_falls_back_to_ollama_model_then_is_overridden(self):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://h.test", "OLLAMA_MODEL": "mistral"})
        assert make().model == "mistral"
        settings.ENV_CONFIG["LITELLM_MODEL"] = "gpt-x"
        assert make().model == "gpt-x"
        assert make({"provider": "litellm", "model": "per-agent"}).model == "per-agent"

    def test_invalid_numbers_fall_back_to_defaults(self):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://h.test", "LITELLM_TIMEOUT": "soon",
                                    "LITELLM_MAX_TOKENS": "lots", "OLLAMA_NUM_CTX": "big"})
        p = make()
        assert (p.timeout, p.max_tokens, p.num_ctx) == (550.0, 10000, 16384)

    def test_content_is_stripped_and_null_content_is_empty(self, litellm):
        litellm.reply(body=completion("  padded \n"))
        litellm.reply(body=completion(None))
        p = make()
        assert p.complete("s", "p") == "padded" and p.complete("s", "p") == ""

    def test_non_string_content_is_stringified(self, litellm):
        litellm.reply(body=completion(["part"]))
        assert make().complete("s", "p") == "['part']"

    @pytest.mark.parametrize("body", [b"not json", {"choices": []}, {"nope": 1}, {"choices": [{}]}, [1]])
    def test_malformed_success_bodies_are_parsing_errors(self, litellm, body):
        litellm.reply(body=body)
        assert make().complete("s", "p").startswith("ERROR_PARSING")

    def test_400_retries_once_without_ollama_only_parameters(self, litellm):
        litellm.reply(400, {"error": {"message": "Unknown parameter: options"}})
        litellm.reply(200, completion("recovered"))
        assert make().complete("s", "p") == "recovered"
        first, second = (r["body"] for r in litellm.requests)
        assert "options" in first and "keep_alive" in first
        assert "options" not in second and "keep_alive" not in second

    def test_persistent_400_is_reported_after_a_single_retry(self, litellm):
        litellm.reply(400, {"error": {"message": "bad request"}})
        litellm.reply(400, {"error": {"message": "still bad"}})
        out = make().complete("s", "p")
        assert out.startswith("ERROR_HTTP") and "HTTP 400" in out and "still bad" in out and len(litellm.requests) == 2

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_failures_redact_the_key(self, litellm, status):
        litellm.reply(status, {"error": {"message": f"Invalid key. Received API Key = {KEY}"}})
        out = make().complete("s", "p")
        assert out.startswith("ERROR_AUTH") and str(status) in out and KEY not in out

    def test_server_error_message_is_extracted_and_key_redacted(self, litellm):
        litellm.reply(500, {"error": {"message": f"upstream exploded for {KEY}"}})
        out = make().complete("s", "p")
        assert out.startswith("ERROR_HTTP") and "HTTP 500" in out and "upstream exploded" in out
        assert KEY not in out and "***" in out

    @pytest.mark.parametrize("body,expect", [
        ({"detail": "model not found"}, "model not found"), ({"message": "plain message"}, "plain message"),
        ({"error": "string error"}, "string error"), (b"<html>Bad Gateway</html>", "Bad Gateway"),
        ({"error": {"message": "x" * 600}}, "…"),
    ])
    def test_various_error_body_shapes(self, litellm, body, expect):
        litellm.reply(502, body)
        out = make().complete("s", "p")
        assert out.startswith("ERROR_HTTP") and expect in out and len(out) < 600

    def test_rate_limit_and_redirect_hint(self, litellm):
        litellm.reply(429, {"error": {"message": "slow down"}})
        assert "HTTP 429" in make().complete("s", "p")
        litellm.reply(301, {})
        assert "https://" in make().complete("s", "p")

    def test_unreachable_server(self, server):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": server.url, "LITELLM_API_KEY": KEY, "LITELLM_MODEL": "m"})
        p = make()
        server.close()
        out = p.complete("s", "p")
        assert out.startswith("ERROR_CONNECTION_FAILED") and KEY not in out

    def test_read_timeout(self, litellm):
        settings.ENV_CONFIG["LITELLM_TIMEOUT"] = "0.3"
        litellm.reply(200, completion("late"), delay=1.5)
        out = make().complete("s", "p")
        assert out.startswith("ERROR_TIMEOUT") and "0.3s" in out

    def test_missing_configuration_names_what_is_missing(self):
        settings.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        assert "LITELLM_BASE_URL" in make().complete("s", "p")
        settings.ENV_CONFIG["LITELLM_BASE_URL"] = "https://h.test"
        assert "LITELLM_API_KEY" in make().complete("s", "p")

    @pytest.mark.parametrize("bad", ["litellm.test:4000", "ftp://h.test", "http://", "http://h.test:notaport"])
    def test_invalid_base_url(self, bad):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": bad, "LITELLM_API_KEY": KEY, "LITELLM_MODEL": "m"})
        out = make().complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "invalid" in out


class TestActivateWithProvider:
    def test_agent_runs_a_command_returned_by_the_proxy(self, litellm, make_agent, capsys):
        litellm.reply(body=completion('```json\n{"execute": "echo from-proxy"}\n```'))
        agent = make_agent()
        agent.tools = ["python"]
        litellm.queue[0] = (200, completion('{"execute": "python -c \\"print(42)\\""}'), 0)
        agent.activate("do it")
        out = capsys.readouterr().out
        assert "42" in out and "my-model" in out

    @pytest.mark.parametrize("status,prefix", [(401, "ERROR_AUTH"), (500, "ERROR_HTTP")])
    def test_proxy_errors_are_shown_as_errors_not_chat_text(self, litellm, make_agent, capsys, status, prefix):
        litellm.reply(status, {"error": {"message": "nope"}})
        make_agent().activate("hi")
        out = capsys.readouterr().out
        assert prefix in out and "Response" not in out

    def test_config_error_is_shown_as_an_error(self, make_agent, capsys):
        settings.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        make_agent().activate("hi")
        out = capsys.readouterr().out
        assert "ERROR_CONFIG" in out and "Response" not in out

    def test_api_key_never_reaches_output_prompt_or_memory_log(self, litellm, tmp_path, capsys):
        litellm.reply(401, {"error": {"message": f"bad key {KEY}"}})
        litellm.reply(body=completion('{"execute": "python -c pass"}'))
        a = agent_mod.AgenticAI("a", "r", "SYS", ["python"], str(tmp_path / "ws"),
                                memory={"provider": "file", "options": {"dir": str(tmp_path / "mem")}, "log": True})
        a.activate("one")
        a.activate("two")
        everything = capsys.readouterr().out + json.dumps([r["body"] for r in litellm.requests])
        everything += (tmp_path / "mem" / "agent_log" / "a.md").read_text()
        assert KEY not in everything


class TestStatusAndProbes:
    def test_litellm_ok_and_model_listed(self, litellm):
        text = "\n".join(llm_factory.status_lines())
        assert "LiteLLM proxy" in text and "reachable (HTTP 200)" in text and "not in the provider" not in text
        assert KEY not in text and "API key  : set" in text
        assert litellm.requests[0]["path"] == "/v1/models"
        assert litellm.requests[0]["headers"]["Authorization"] == f"Bearer {KEY}"

    def test_warns_when_model_not_listed(self, litellm):
        settings.ENV_CONFIG["LITELLM_MODEL"] = "ghost"
        assert "Model 'ghost' is not in the provider's model list" in "\n".join(llm_factory.status_lines())

    def test_unexpected_models_shape_is_tolerated(self, litellm):
        litellm.reply(200, {"weird": True})
        text = "\n".join(llm_factory.status_lines())
        assert "reachable" in text and "not in the provider" not in text

    def test_rejected_key_unreachable_and_invalid_url(self, litellm):
        litellm.reply(401, {"error": {"message": "no"}})
        assert "rejected the API key" in "\n".join(llm_factory.status_lines())
        litellm.close()
        text = "\n".join(llm_factory.status_lines())
        assert "Cannot reach LiteLLM proxy" in text and KEY not in text
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "not-a-url"})
        assert "invalid" in "\n".join(llm_factory.status_lines())

    def test_incomplete_config_is_explained_without_network(self):
        settings.ENV_CONFIG["LLM_PROVIDER"] = "litellm"
        text = "\n".join(llm_factory.status_lines())
        assert "NOT SET" in text and "needs a base URL" in text

    def test_missing_model_warns_but_still_probes(self, server):
        settings.ENV_CONFIG.update({"LLM_PROVIDER": "openai", "OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": server.url + "/v1"})
        text = "\n".join(llm_factory.status_lines())
        assert "No model set" in text and "reachable" in text

    def test_check_false_makes_no_request(self, litellm):
        llm_factory.status_lines(check=False)
        assert litellm.requests == []

    def test_base_url_credentials_are_never_displayed(self):
        settings.ENV_CONFIG.update({"LITELLM_BASE_URL": "https://user:hunter2@h.test:4000/x", "LITELLM_API_KEY": KEY})  # trufflehog:ignore
        text = "\n".join(llm_factory.status_lines(check=False))
        assert "hunter2" not in text and "https://h.test:4000/x" in text

    def test_display_url_handles_garbage(self):
        assert netutil.display_url("not a url") == "not a url"
        assert netutil.display_url("http://h:bad") == "http://h:bad"

    def test_http_500_on_probe(self, litellm):
        litellm.reply(500, {"error": "down"})
        assert "❌" in "\n".join(llm_factory.status_lines())


class TestOllama:
    def _cfg(self, server, model="llama3"):
        settings.ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port), "OLLAMA_MODEL": model})

    def test_request_shape_and_reply(self, server):
        self._cfg(server)
        server.reply(200, {"message": {"role": "assistant", "content": "  from ollama  "}})
        assert make().complete("sys", "usr") == "from ollama"
        req = server.requests[0]
        assert req["path"] == "/api/chat" and req["body"] == {
            "model": "llama3", "stream": False,
            "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]}

    def test_a_whole_conversation_is_sent_not_just_the_last_message(self, server):
        self._cfg(server)
        server.reply(200, {"message": {"content": "done"}})
        history = [{"role": "user", "content": "task"}, {"role": "assistant", "content": '{"execute": "ls"}'},
                   {"role": "user", "content": "Result of `ls`: a.txt"}]
        assert make().chat("sys", history) == "done"
        assert server.requests[0]["body"]["messages"] == [{"role": "system", "content": "sys"}] + history

    def test_per_agent_model_and_timeout_options(self):
        p = make({"provider": "ollama", "model": "qwen", "timeout": 7})
        assert (p.model, p.timeout) == ("qwen", 7.0)
        settings.ENV_CONFIG["OLLAMA_TIMEOUT"] = "9"
        assert make().timeout == 9.0
        settings.ENV_CONFIG["OLLAMA_TIMEOUT"] = "soon"
        assert make().timeout == 120.0

    def test_errors(self, monkeypatch):
        import urllib.error
        import urllib.request
        p = make()
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("t")))
        assert p.complete("s", "p").startswith("ERROR_TIMEOUT")
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(urllib.error.URLError("refused")))
        assert p.complete("s", "p").startswith("ERROR_CONNECTION_FAILED")
        monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(ValueError("odd")))
        assert p.complete("s", "p").startswith("ERROR_PARSING")

    def test_timeout_is_passed_to_urlopen(self, server, monkeypatch):
        import urllib.request
        self._cfg(server)
        seen = {}
        real = urllib.request.urlopen
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: seen.update(t=timeout) or real(req, timeout=timeout))
        server.reply(200, {"response": "ok"})
        make({"provider": "ollama", "timeout": 3}).complete("s", "p")
        assert seen["t"] == 3.0

    def test_status_reachable_model_pulled_missing_and_odd_answers(self, server):
        self._cfg(server)
        assert "not pulled" not in "\n".join(llm_factory.status_lines())
        self._cfg(server, "qwen")
        assert "ollama pull qwen" in "\n".join(llm_factory.status_lines())
        server.reply(200, {"unexpected": 1})
        assert "reachable" in "\n".join(llm_factory.status_lines())
        server.reply(500, {})
        assert "HTTP 500" in "\n".join(llm_factory.status_lines())

    def test_status_when_not_running_and_with_a_bad_host(self, server):
        self._cfg(server)
        server.close()
        assert "ollama serve" in "\n".join(llm_factory.status_lines())
        settings.ENV_CONFIG.update({"OLLAMA_HOST": "bad host name", "OLLAMA_PORT": "x"})
        assert "❌" in "\n".join(llm_factory.status_lines())

    def test_status_without_probe(self):
        assert "http://localhost:11434" in "\n".join(llm_factory.status_lines(check=False))


class TestHttpHelper:
    def test_keepalive_options_include_so_keepalive(self):
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in netutil.keepalive_socket_options()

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

        monkeypatch.setattr(http.client, "HTTPSConnection", FakeConn)
        status, text = netutil.http_request("POST", "https://llm.test/p?q=1", {"X": "y"}, {"a": 1}, 3, 9)
        assert (status, text) == (200, '{"ok": true}')
        assert seen["host"] == "llm.test" and seen["port"] == 443 and (seen["connect_timeout"], seen["read_timeout"]) == (3, 9)
        assert seen["target"] == "/p?q=1" and json.loads(seen["body"]) == {"a": 1} and seen["closed"]

    def test_get_sends_no_body_and_empty_path_becomes_slash(self, server):
        status, _ = netutil.http_request("GET", server.url, {}, None, 3, 3)
        assert status == 200 and server.requests[0]["path"] == "/" and server.requests[0]["body"] is None

    def test_models_listed_shapes(self):
        assert netutil.models_listed('{"data": [{"id": "a"}, 5, {"x": 1}]}') == ["a"]
        assert netutil.models_listed('[{"id": "t"}]') == ["t"]
        assert netutil.models_listed('{"x": 1}') is None and netutil.models_listed("5") is None
        assert netutil.models_listed("not json") is None

    def test_provider_config_helpers(self):
        cfg = ProviderConfig({"Model": "m", "empty": ""})
        assert cfg.option("model") == "m" and cfg.option("empty", "d") == "d"
        settings.ENV_CONFIG["A_KEY"] = "from-file"
        assert cfg.get("A_KEY", option="nope") == "from-file" and cfg.get("MISSING", "dflt") == "dflt"
        assert cfg.first(("NOPE", "A_KEY")) == "from-file" and cfg.first(("NOPE",), "d") == "d"
        assert ProviderConfig({"api_key_env": "CUSTOM_KEY_VAR"}).api_key(("A_KEY",)) == ""
        settings.ENV_CONFIG["CUSTOM_KEY_VAR"] = "named"
        assert ProviderConfig({"api_key_env": "CUSTOM_KEY_VAR"}).api_key(("A_KEY",)) == "named"

    def test_minimal_provider_defaults(self):
        class Tiny(LLMProvider):
            name = "tiny"
            label = "Tiny"

            def complete(self, system_prompt, user_prompt):
                return "x"
        p = Tiny()
        assert p.secrets() == [] and p.status_lines()[0].endswith("Tiny") and Tiny.availability() == (True, "ready")

    def test_openai_engine_without_a_base_url_or_key_requirement(self):
        class Bare(OpenAICompatibleProvider):
            name = "bare"
            label = "Bare"
            needs_key = False
        p = Bare(ProviderConfig({"model": "m"}))
        assert "needs a base URL" in p.complete("s", "p")
        p2 = Bare(ProviderConfig({"model": "m", "base_url": "http://127.0.0.1:1"}))
        assert p2.api_key == "" and p2.request_headers() == {} and "not needed" in "\n".join(p2.status_lines(check=False))
