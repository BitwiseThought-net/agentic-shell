"""Every cloud LLM provider, exercised over real HTTP against a local fake server.

The OpenAI-compatible family shares one implementation and is tested from one table; Anthropic, Azure and
Bedrock have their own wire formats and their own tests."""
import json
import re

import pytest

from agentic_shell import llm as llm_factory
from fake_servers import completion

# name -> (setting prefix, accepted key variables, token-limit parameter, documented default base URL)
FAMILY = {
    "openai":     ("OPENAI", ("OPENAI_API_KEY",), "max_completion_tokens", "https://api.openai.com/v1"),
    "mistral":    ("MISTRAL", ("MISTRAL_API_KEY",), "max_tokens", "https://api.mistral.ai/v1"),
    "xai":        ("XAI", ("XAI_API_KEY",), "max_tokens", "https://api.x.ai/v1"),
    "groq":       ("GROQ", ("GROQ_API_KEY",), "max_tokens", "https://api.groq.com/openai/v1"),
    "together":   ("TOGETHER", ("TOGETHER_API_KEY",), "max_tokens", "https://api.together.xyz/v1"),
    "fireworks":  ("FIREWORKS", ("FIREWORKS_API_KEY",), "max_tokens", "https://api.fireworks.ai/inference/v1"),
    "gemini":     ("GEMINI", ("GEMINI_API_KEY", "GOOGLE_API_KEY"), "max_tokens", "https://generativelanguage.googleapis.com/v1beta/openai"),
    "openrouter": ("OPENROUTER", ("OPENROUTER_API_KEY",), "max_tokens", "https://openrouter.ai/api/v1"),
}
KEY = "sk-test-secret-1234"


@pytest.fixture(autouse=True)
def providers_loaded():
    llm_factory.registry.ensure_discovered()


@pytest.fixture
def configure(monkeypatch, server):
    """Points a provider at the fake server through ITS OWN environment variables."""
    def _configure(name, **extra):
        prefix, keys, _, _ = FAMILY[name]
        monkeypatch.setenv(keys[0], KEY)
        monkeypatch.setenv(f"{prefix}_MODEL", "model-x")
        monkeypatch.setenv(f"{prefix}_BASE_URL", server.url + "/v9")
        for variable, value in extra.items():
            monkeypatch.setenv(f"{prefix}_{variable}", str(value))
        return llm_factory.create_provider(name)
    return _configure


@pytest.mark.parametrize("name", sorted(FAMILY))
class TestOpenAICompatibleFamily:
    def test_documented_default_base_url_and_labels(self, name):
        prefix, keys, param, default_url = FAMILY[name]
        cls = llm_factory.registry.providers[name]
        assert cls.default_base_url == default_url and cls.api_key_keys == keys and cls.max_tokens_param == param
        assert cls.label and cls.description and not cls.local

    def test_request_wire_format(self, configure, server, name):
        _, _, param, _ = FAMILY[name]
        out = configure(name).complete("be brief", "hello?")
        assert out == "hello"
        request = server.requests[0]
        assert (request["method"], request["path"]) == ("POST", "/v9/chat/completions")
        assert request["headers"]["Authorization"] == f"Bearer {KEY}" and request["headers"]["Content-Type"] == "application/json"
        assert request["body"] == {"model": "model-x", param: 4096,
                                   "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello?"}]}

    def test_temperature_timeout_and_token_limit_settings(self, configure, server, name):
        _, _, param, _ = FAMILY[name]
        provider = configure(name, TEMPERATURE="0.2", MAX_TOKENS="77", TIMEOUT="9")
        provider.complete("s", "p")
        assert server.requests[0]["body"]["temperature"] == 0.2 and server.requests[0]["body"][param] == 77
        assert provider.timeout == 9.0

    def test_per_agent_options_beat_the_environment(self, configure, server, name, monkeypatch):
        configure(name)
        other = llm_factory.create_provider({"provider": name, "model": "agent-model", "base_url": server.url + "/v7",
                                             "max_tokens": 11, "temperature": 0.9, "timeout": 5})
        other.complete("s", "p")
        request = server.requests[0]
        assert request["path"] == "/v7/chat/completions" and request["body"]["model"] == "agent-model"
        assert request["body"]["temperature"] == 0.9 and other.timeout == 5.0

    def test_the_key_can_come_from_any_named_variable(self, configure, server, name, monkeypatch):
        configure(name)
        monkeypatch.setenv("MY_PRIVATE_KEY", "other-key")
        llm_factory.create_provider({"provider": name, "api_key_env": "MY_PRIVATE_KEY", "base_url": server.url}).complete("s", "p")
        assert server.requests[0]["headers"]["Authorization"] == "Bearer other-key"

    def test_missing_pieces_are_explained_before_any_request(self, monkeypatch, server, name):
        prefix, keys, _, _ = FAMILY[name]
        assert llm_factory.create_provider(name).complete("s", "p").startswith(f"ERROR_CONFIG")     # no key at all
        monkeypatch.setenv(keys[0], KEY)
        out = llm_factory.create_provider({"provider": name, "base_url": server.url}).complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "model" in out.lower()
        assert server.requests == []

    def test_error_mapping_and_redaction(self, configure, server, name):
        provider = configure(name)
        server.reply(401, {"error": {"message": f"bad key {KEY}"}})
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_AUTH") and FAMILY[name][1][0] in out and KEY not in out
        server.reply(500, {"error": {"message": f"upstream broke for {KEY}"}})
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_HTTP") and "HTTP 500" in out and KEY not in out
        server.reply(429, {"error": {"message": "slow down"}})
        assert "HTTP 429" in provider.complete("s", "p")

    def test_a_400_is_not_retried_for_providers_without_optional_extras(self, configure, server, name):
        provider = configure(name)
        server.reply(400, {"error": {"message": "bad"}})
        assert provider.complete("s", "p").startswith("ERROR_HTTP") and len(server.requests) == 1

    def test_probe_checks_the_models_list(self, configure, server, name):
        provider = configure(name)
        text = "\n".join(provider.status_lines())
        assert "reachable (HTTP 200)" in text and f"Model '" in text and "model-x" in text and KEY not in text
        assert server.requests[-1]["path"] == "/v9/models"

    def test_status_without_a_key_does_not_probe(self, monkeypatch, server, name):
        text = "\n".join(llm_factory.create_provider({"provider": name, "base_url": server.url}).status_lines())
        assert "NOT SET" in text and "❌" in text and server.requests == []


class TestFamilySpecifics:
    def test_gemini_falls_back_to_google_api_key(self, monkeypatch, server):
        monkeypatch.setenv("GOOGLE_API_KEY", "g-key")
        llm_factory.create_provider({"provider": "gemini", "model": "m", "base_url": server.url}).complete("s", "p")
        assert server.requests[0]["headers"]["Authorization"] == "Bearer g-key"
        monkeypatch.setenv("GEMINI_API_KEY", "gem-key")                    # the first name wins when both are set
        llm_factory.create_provider({"provider": "gemini", "model": "m", "base_url": server.url}).complete("s", "p")
        assert server.requests[1]["headers"]["Authorization"] == "Bearer gem-key"

    def test_openrouter_attribution_headers_only_when_configured(self, monkeypatch, server):
        monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
        spec = {"provider": "openrouter", "model": "m", "base_url": server.url}
        llm_factory.create_provider(spec).complete("s", "p")
        assert "HTTP-Referer" not in server.requests[0]["headers"] and "X-Title" not in server.requests[0]["headers"]
        monkeypatch.setenv("OPENROUTER_SITE_URL", "https://my.site.test")
        monkeypatch.setenv("OPENROUTER_APP_NAME", "agentic-shell")
        llm_factory.create_provider(spec).complete("s", "p")
        headers = server.requests[1]["headers"]
        assert headers["HTTP-Referer"] == "https://my.site.test" and headers["X-Title"] == "agentic-shell"

    def test_together_bare_list_of_models_is_understood(self, monkeypatch, server):
        monkeypatch.setenv("TOGETHER_API_KEY", KEY)
        server.reply(200, [{"id": "model-x"}, {"id": "other"}])
        text = "\n".join(llm_factory.create_provider({"provider": "together", "model": "model-x", "base_url": server.url}).status_lines())
        assert "reachable" in text and "not in the provider's model list" not in text

    def test_unknown_model_is_flagged(self, monkeypatch, server):
        monkeypatch.setenv("GROQ_API_KEY", KEY)
        text = "\n".join(llm_factory.create_provider({"provider": "groq", "model": "ghost", "base_url": server.url}).status_lines())
        assert "Model 'ghost' is not in the provider's model list" in text

    def test_missing_model_still_verifies_the_key_and_server(self, monkeypatch, server):
        monkeypatch.setenv("MISTRAL_API_KEY", KEY)
        text = "\n".join(llm_factory.create_provider({"provider": "mistral", "base_url": server.url}).status_lines())
        assert "No model set" in text and "reachable" in text

    def test_connection_failure_and_timeout(self, monkeypatch, server):
        monkeypatch.setenv("XAI_API_KEY", KEY)
        provider = llm_factory.create_provider({"provider": "xai", "model": "m", "base_url": server.url, "timeout": 0.3})
        server.reply(200, completion("late"), delay=1.5)
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_TIMEOUT") and "0.3s" in out
        server.close()
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_CONNECTION_FAILED") and KEY not in out
        assert "Cannot reach" in "\n".join(provider.status_lines())

    def test_unusual_replies(self, monkeypatch, server):
        monkeypatch.setenv("OPENAI_API_KEY", KEY)
        provider = llm_factory.create_provider({"provider": "openai", "model": "m", "base_url": server.url})
        server.reply(200, completion(None))
        server.reply(200, completion("  padded \n"))
        server.reply(200, {"choices": []})
        server.reply(301, {})
        assert provider.complete("s", "p") == "" and provider.complete("s", "p") == "padded"
        assert provider.complete("s", "p").startswith("ERROR_PARSING")
        assert "https://" in provider.complete("s", "p")

    def test_an_invalid_base_url_is_a_config_error(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", KEY)
        out = llm_factory.create_provider({"provider": "openai", "model": "m", "base_url": "not-a-url"}).complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "invalid" in out

    def test_provider_status_text_survives_a_status_check_with_no_probe(self, monkeypatch, server):
        monkeypatch.setenv("OPENAI_API_KEY", KEY)
        text = "\n".join(llm_factory.create_provider({"provider": "openai", "model": "m", "base_url": server.url}).status_lines(check=False))
        assert "API key  : set" in text and server.requests == []


class TestAnthropic:
    @pytest.fixture
    def provider(self, monkeypatch, server):
        monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-x")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", server.url)
        server.default_body = {"content": [{"type": "text", "text": "Hello "}, {"type": "thinking", "thinking": "..."},
                                           {"type": "text", "text": "world"}]}
        return llm_factory.create_provider("anthropic")

    def test_native_messages_wire_format(self, provider, server):
        assert provider.complete("be brief", "hi") == "Hello world"        # text blocks joined, others ignored
        request = server.requests[0]
        assert (request["method"], request["path"]) == ("POST", "/v1/messages")
        assert request["headers"]["x-api-key"] == KEY and request["headers"]["anthropic-version"] == "2023-06-01"
        assert "Authorization" not in request["headers"]
        assert request["body"] == {"model": "claude-x", "max_tokens": 4096, "system": "be brief",
                                   "messages": [{"role": "user", "content": "hi"}]}

    def test_version_temperature_and_limit_settings(self, provider, server, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_VERSION", "2099-01-01")
        monkeypatch.setenv("ANTHROPIC_TEMPERATURE", "0.4")
        monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "321")
        llm_factory.create_provider("anthropic").complete("s", "p")
        request = server.requests[0]
        assert request["headers"]["anthropic-version"] == "2099-01-01"
        assert request["body"]["temperature"] == 0.4 and request["body"]["max_tokens"] == 321

    def test_errors_and_probe(self, provider, server):
        server.reply(401, {"type": "error", "error": {"type": "authentication_error", "message": f"invalid {KEY}"}})
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_AUTH") and "ANTHROPIC_API_KEY" in out and KEY not in out
        text = "\n".join(provider.status_lines())
        assert "reachable" in text and server.requests[-1]["path"] == "/v1/models" and server.requests[-1]["headers"]["x-api-key"] == KEY

    def test_empty_content_is_an_empty_reply(self, provider, server):
        server.reply(200, {"content": []})
        assert provider.complete("s", "p") == ""
        server.reply(200, {"nope": 1})
        assert provider.complete("s", "p").startswith("ERROR_PARSING")


class TestAzure:
    @pytest.fixture
    def provider(self, monkeypatch, server):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", KEY)
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", server.url)
        monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "my deploy/1")
        return llm_factory.create_provider("azure")

    def test_deployment_url_header_and_body(self, provider, server):
        assert provider.complete("s", "p") == "hello"
        request = server.requests[0]
        assert request["path"] == "/openai/deployments/my%20deploy%2F1/chat/completions?api-version=2024-10-21"
        assert request["headers"]["api-key"] == KEY and "Authorization" not in request["headers"]
        assert "model" not in request["body"] and request["body"]["max_completion_tokens"] == 4096

    def test_api_version_override_and_the_probe(self, provider, server, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2030-01-01")
        provider = llm_factory.create_provider("azure")
        text = "\n".join(provider.status_lines())
        assert server.requests[-1]["path"] == "/openai/models?api-version=2030-01-01"
        assert "reachable" in text and "not in the provider's model list" not in text   # base models != deployments

    def test_missing_endpoint_or_deployment(self, monkeypatch):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", KEY)
        assert llm_factory.create_provider("azure").complete("s", "p").startswith("ERROR_CONFIG")


AK, SK = "AKIDEXAMPLE", "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"


class TestBedrock:
    @pytest.fixture
    def bedrock(self):
        import importlib
        return importlib.import_module(llm_factory.registry.providers["bedrock"].__module__)

    @pytest.fixture
    def base(self, monkeypatch, server):
        monkeypatch.setenv("BEDROCK_ENDPOINT", server.url)
        monkeypatch.setenv("AWS_REGION", "us-east-1")
        monkeypatch.setenv("BEDROCK_MODEL_ID", "anthropic.model-v1:0")
        server.default_body = {"output": {"message": {"content": [{"text": "Hi "}, {"reasoningContent": {}}, {"text": "there"}]}}}

    def test_aws_published_signature_v4_test_vector(self, bedrock):
        headers = bedrock.sigv4_headers("GET", "https://example.amazonaws.com/", "us-east-1", "service", AK, SK,
                                        amz_date="20150830T123600Z")
        assert headers["Authorization"].endswith("Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31")
        assert "SignedHeaders=host;x-amz-date" in headers["Authorization"] and headers["x-amz-date"] == "20150830T123600Z"

    def test_bearer_api_key_mode(self, base, server, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", KEY)
        provider = llm_factory.create_provider("bedrock")
        assert provider.complete("be brief", "hi") == "Hi there"
        request = server.requests[0]
        assert request["path"] == "/model/anthropic.model-v1%3A0/converse"           # ':' percent-encoded in the URL
        assert request["headers"]["Authorization"] == f"Bearer {KEY}" and "x-amz-date" not in request["headers"]
        assert request["body"] == {"messages": [{"role": "user", "content": [{"text": "hi"}]}],
                                   "system": [{"text": "be brief"}], "inferenceConfig": {"maxTokens": 4096}}

    def test_sigv4_mode_signature_matches_an_independent_recomputation(self, base, server, monkeypatch, bedrock):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", AK)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SK)
        monkeypatch.setenv("BEDROCK_TEMPERATURE", "0.5")
        llm_factory.create_provider("bedrock").complete("s", "p")
        request = server.requests[0]
        auth = request["headers"]["Authorization"]
        assert re.match(rf"AWS4-HMAC-SHA256 Credential={AK}/\d{{8}}/us-east-1/bedrock/aws4_request, SignedHeaders=host;x-amz-date, Signature=[0-9a-f]{{64}}$", auth)
        assert request["body"]["inferenceConfig"]["temperature"] == 0.5
        again = bedrock.sigv4_headers("POST", server.url + request["path"], "us-east-1", "bedrock", AK, SK, None,
                                      json.dumps(request["body"]).encode("utf-8"), request["headers"]["x-amz-date"])
        assert again["Authorization"] == auth

    def test_session_token_is_signed_and_sent(self, base, server, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", AK)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SK)
        monkeypatch.setenv("AWS_SESSION_TOKEN", "tok123")
        llm_factory.create_provider("bedrock").complete("s", "p")
        request = server.requests[0]
        assert request["headers"]["x-amz-security-token"] == "tok123"
        assert "SignedHeaders=host;x-amz-date;x-amz-security-token" in request["headers"]["Authorization"]

    def test_a_different_body_gives_a_different_signature(self, bedrock):
        sign = lambda payload: bedrock.sigv4_headers("POST", "https://h.test/model/a%3Ab/converse?x=1&a=2", "us-east-1", "bedrock", AK, SK,
                                                     None, payload, "20260101T000000Z")["Authorization"]
        assert sign(b"{}") != sign(b'{"a":1}') and sign(b"{}") == sign(b"{}")

    def test_region_default_variable_and_endpoint_default(self, monkeypatch):
        monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-2")
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", KEY)
        monkeypatch.setenv("BEDROCK_MODEL_ID", "m")
        assert llm_factory.create_provider("bedrock").base == "https://bedrock-runtime.eu-west-2.amazonaws.com"

    @pytest.mark.parametrize("env,message", [
        ({}, "region"),
        ({"AWS_REGION": "us-east-1"}, "AWS_BEARER_TOKEN_BEDROCK"),
        ({"AWS_REGION": "us-east-1", "AWS_BEARER_TOKEN_BEDROCK": KEY}, "model id"),
    ])
    def test_config_problems(self, monkeypatch, env, message):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        out = llm_factory.create_provider("bedrock").complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and message in out

    def test_secrets_are_redacted_and_auth_failures_say_credentials(self, base, server, monkeypatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", AK)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SK)
        provider = llm_factory.create_provider("bedrock")
        server.reply(403, {"message": f"signature mismatch for {SK}"})
        out = provider.complete("s", "p")
        assert out.startswith("ERROR_AUTH") and "rejected the credentials" in out and SK not in out
        server.reply(500, {"message": f"boom {SK}"})
        assert SK not in provider.complete("s", "p")
        assert sorted(provider.secrets()) == [SK]

    def test_status_never_probes_and_names_the_auth_mode(self, base, server, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", KEY)
        text = "\n".join(llm_factory.create_provider("bedrock").status_lines())
        assert "Bedrock API key" in text and "No live probe" in text and server.requests == []
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK")
        assert "Auth     : NOT SET" in "\n".join(llm_factory.create_provider("bedrock").status_lines())
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", AK)
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SK)
        assert "Signature V4" in "\n".join(llm_factory.create_provider("bedrock").status_lines())
        assert KEY not in text and SK not in text

    def test_per_agent_model_and_unusual_replies(self, base, server, monkeypatch):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", KEY)
        provider = llm_factory.create_provider({"provider": "bedrock", "model": "eu.other-model", "max_tokens": 9})
        server.reply(200, {"output": {"message": {"content": []}}})
        assert provider.complete("s", "p") == "" and server.requests[0]["path"] == "/model/eu.other-model/converse"
        assert server.requests[0]["body"]["inferenceConfig"]["maxTokens"] == 9
        server.reply(200, {"output": {}})
        assert provider.complete("s", "p").startswith("ERROR_PARSING")

    def test_status_with_no_region_but_an_endpoint_override(self, monkeypatch, server):
        monkeypatch.setenv("BEDROCK_ENDPOINT", server.url + "/")
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", KEY)
        monkeypatch.setenv("BEDROCK_MODEL_ID", "m")
        assert llm_factory.create_provider("bedrock").base == server.url


class TestErrorTextRedaction:
    def test_secrets_are_redacted_before_truncation_so_none_survives_half_cut(self):
        from agentic_shell.netutil import error_text
        secret = "SUPERSECRETVALUE1234"
        body = json.dumps({"error": {"message": "x" * 290 + secret}})
        out = error_text(body, [secret], 300)
        assert "SUPERSECRET" not in out and "VALUE1234" not in out and len(out) <= 300

    def test_one_string_a_list_and_nothing_are_all_accepted(self):
        from agentic_shell.netutil import error_text
        assert error_text('{"error": "a s1 b s2"}', "s1") == "a *** b s2"
        assert error_text('{"error": "a s1 b s2"}', ["s1", "s2"]) == "a *** b ***"
        assert error_text("plain s1", None) == "plain s1" and error_text("plain", []) == "plain"
