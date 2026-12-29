"""Every provider sends the WHOLE conversation (what an agent loop needs), in that provider's own format."""
import json

import pytest

from agentic_shell import llm as llm_factory
from agentic_shell.llm.base import LLMProvider, as_messages, flatten_messages

CONVERSATION = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": '{"execute": "ls"}'},
                {"role": "user", "content": "Result of `ls` (status: ok):\na.txt"}]


@pytest.fixture(autouse=True)
def providers_loaded():
    llm_factory.registry.ensure_discovered()


class TestWireFormats:
    @pytest.mark.parametrize("name", ["openai", "mistral", "xai", "groq", "together", "fireworks", "gemini", "openrouter"])
    def test_openai_style_providers_send_system_then_every_message(self, monkeypatch, server, name):
        prefix = {"openai": "OPENAI", "mistral": "MISTRAL", "xai": "XAI", "groq": "GROQ", "together": "TOGETHER",
                  "fireworks": "FIREWORKS", "gemini": "GEMINI", "openrouter": "OPENROUTER"}[name]
        monkeypatch.setenv(f"{prefix}_API_KEY", "k")
        provider = llm_factory.create_provider({"provider": name, "model": "m", "base_url": server.url})
        assert provider.chat("SYS", CONVERSATION) == "hello"
        assert server.requests[0]["body"]["messages"] == [{"role": "system", "content": "SYS"}] + CONVERSATION

    def test_litellm(self, monkeypatch, server):
        monkeypatch.setenv("LITELLM_API_KEY", "k")
        monkeypatch.setenv("LITELLM_BASE_URL", server.url)
        monkeypatch.setenv("LITELLM_MODEL", "m")
        llm_factory.create_provider("litellm").chat("SYS", CONVERSATION)
        assert server.requests[0]["body"]["messages"] == [{"role": "system", "content": "SYS"}] + CONVERSATION
        assert "options" in server.requests[0]["body"]               # its provider-specific extras still ride along

    def test_azure(self, monkeypatch, server):
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", server.url)
        monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "dep")
        llm_factory.create_provider("azure").chat("SYS", CONVERSATION)
        body = server.requests[0]["body"]
        assert body["messages"] == [{"role": "system", "content": "SYS"}] + CONVERSATION and "model" not in body

    def test_anthropic_puts_the_system_prompt_outside_the_messages(self, monkeypatch, server):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        server.default_body = {"content": [{"type": "text", "text": "ok"}]}
        provider = llm_factory.create_provider({"provider": "anthropic", "model": "m", "base_url": server.url})
        assert provider.chat("SYS", CONVERSATION) == "ok"
        body = server.requests[0]["body"]
        assert body["system"] == "SYS" and body["messages"] == CONVERSATION

    def test_bedrock_wraps_each_message_in_content_blocks_and_keeps_the_roles(self, monkeypatch, server):
        monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "k")
        monkeypatch.setenv("BEDROCK_ENDPOINT", server.url)
        monkeypatch.setenv("BEDROCK_MODEL_ID", "m")
        server.default_body = {"output": {"message": {"content": [{"text": "ok"}]}}}
        assert llm_factory.create_provider("bedrock").chat("SYS", CONVERSATION) == "ok"
        body = server.requests[0]["body"]
        assert body["system"] == [{"text": "SYS"}]
        assert body["messages"] == [{"role": m["role"], "content": [{"text": m["content"]}]} for m in CONVERSATION]

    def test_ollama(self, monkeypatch, server):
        from agentic_shell.settings import ENV_CONFIG
        ENV_CONFIG.update({"OLLAMA_HOST": "127.0.0.1", "OLLAMA_PORT": str(server.port)})
        server.default_body = {"message": {"content": "ok"}}
        assert llm_factory.create_provider("ollama").chat("SYS", CONVERSATION) == "ok"
        assert server.requests[0]["body"]["messages"] == [{"role": "system", "content": "SYS"}] + CONVERSATION

    def test_complete_is_still_a_single_user_message(self, monkeypatch, server):
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        llm_factory.create_provider({"provider": "openai", "model": "m", "base_url": server.url}).complete("SYS", "just one")
        assert server.requests[0]["body"]["messages"][1:] == [{"role": "user", "content": "just one"}]

    def test_the_retry_without_extras_resends_the_whole_conversation(self, monkeypatch, server):
        monkeypatch.setenv("LITELLM_API_KEY", "k")
        monkeypatch.setenv("LITELLM_BASE_URL", server.url)
        monkeypatch.setenv("LITELLM_MODEL", "m")
        server.reply(400, {"error": {"message": "unknown parameter"}})
        server.reply(200, {"choices": [{"message": {"content": "recovered"}}]})
        assert llm_factory.create_provider("litellm").chat("SYS", CONVERSATION) == "recovered"
        assert all(r["body"]["messages"][1:] == CONVERSATION for r in server.requests) and "options" not in server.requests[1]["body"]


class TestProviderContract:
    def test_a_provider_that_only_implements_complete_still_works_with_conversations(self):
        class Old(LLMProvider):
            name = "old-style"

            def complete(self, system_prompt, user_prompt):
                self.seen = (system_prompt, user_prompt)
                return "reply"
        provider = Old()
        assert provider.chat("SYS", CONVERSATION) == "reply"
        assert provider.seen[1] == flatten_messages(CONVERSATION)
        assert provider.seen[1].startswith("User: task\n\nAssistant: ") and provider.seen[1].endswith("a.txt")

    def test_a_single_message_is_not_wrapped_in_a_transcript(self):
        assert flatten_messages([{"role": "user", "content": "just this"}]) == "just this"

    def test_a_provider_implementing_neither_is_rejected_with_a_clear_reason(self):
        class Empty(LLMProvider):
            name = "empty"
        with pytest.raises(TypeError, match="must implement chat"):
            Empty()

    def test_through_the_factory_that_becomes_a_readable_error_not_a_crash(self, tmp_path, monkeypatch):
        from test_plugins import write_plugin
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(tmp_path))
        write_plugin(tmp_path, "llm", "llm-empty.py", "from agentic_shell.llm.base import LLMProvider\nclass E(LLMProvider):\n    name = 'empty'\n")
        llm_factory.discover()
        try:
            assert "must implement chat" in llm_factory.create_provider("empty").chat("s", CONVERSATION)
        finally:
            monkeypatch.delenv("AGENTIC_PLUGIN_DIRS")
            llm_factory.discover()

    def test_as_messages(self):
        assert as_messages("hi") == [{"role": "user", "content": "hi"}]
        original = [{"role": "user", "content": "x"}]
        copy = as_messages(original)
        assert copy == original and copy is not original
