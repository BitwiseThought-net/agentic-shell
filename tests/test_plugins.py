"""The drop-in plugin mechanism: provider files are discovered by path, with no registration anywhere."""
import os
import sys
import textwrap

import pytest

from agentic_shell import llm as llm_factory, agent_memory as memory_factory, plugins
from agentic_shell.llm.base import LLMProvider
from agentic_shell.agent_memory.base import MemoryProvider

MEMORY_PLUGIN = '''
from agentic_shell.agent_memory.base import MemoryProvider, MemoryRecord

class DropIn(MemoryProvider):
    name = "{name}"
    label = "Drop-in {name}"
    description = "written by a test"
    capabilities = frozenset({{"facts"}})

    def setup(self):
        self.items = {{}}

    def remember(self, text, metadata=None):
        self.items[str(len(self.items))] = text
        return str(len(self.items) - 1)

    def recall(self, query, limit=5):
        return [MemoryRecord(id=k, text=v) for k, v in self.items.items() if query in v][:limit]

    def list_memories(self, limit=50):
        return [MemoryRecord(id=k, text=v) for k, v in self.items.items()]

    def get_memory(self, memory_id):
        return MemoryRecord(id=memory_id, text=self.items[memory_id]) if memory_id in self.items else None

    def update_memory(self, memory_id, text):
        if memory_id in self.items:
            self.items[memory_id] = text
            return memory_id

    def forget(self, memory_id):
        return self.items.pop(memory_id, None) is not None

    def clear(self):
        self.items.clear()
'''

LLM_PLUGIN = '''
from agentic_shell.llm.base import OpenAICompatibleProvider

class Acme(OpenAICompatibleProvider):
    name = "acme"
    label = "Acme AI"
    description = "written by a test"
    base_url_key = "ACME_BASE_URL"
    api_key_keys = ("ACME_API_KEY",)
    model_key = "ACME_MODEL"
'''


def write_plugin(root, kind, filename, source):
    path = root / kind / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source) if source.startswith("\n    ") else source, encoding="utf-8")
    return path


@pytest.fixture(autouse=True)
def restore_default_registries(monkeypatch):
    yield
    monkeypatch.delenv("AGENTIC_PLUGIN_DIRS", raising=False)  # the test's extra root must not leak into the re-scan
    llm_factory.discover()
    memory_factory.discover()


@pytest.fixture
def root(tmp_path, monkeypatch):
    folder = tmp_path / "extra_plugins"
    monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", str(folder))
    return folder


class TestBuiltInPlugins:
    EXPECTED_LLM = {"ollama", "litellm", "openai", "anthropic", "gemini", "mistral", "xai", "openrouter",
                    "together", "groq", "fireworks", "azure", "bedrock"}
    EXPECTED_MEMORY = {"file", "ram", "sqlite", "langgraph", "mem0", "zep", "letta", "cognee"}

    def test_every_shipped_provider_loads_without_errors(self):
        llm_factory.discover()
        memory_factory.discover()
        assert llm_factory.registry.errors == [] and memory_factory.registry.errors == []
        assert self.EXPECTED_LLM <= set(llm_factory.registry.names())
        assert self.EXPECTED_MEMORY <= set(memory_factory.registry.names())

    def test_provider_files_follow_the_naming_convention(self):
        for kind, registry in (("llm", llm_factory.registry), ("memory", memory_factory.registry)):
            registry.ensure_discovered()
            for name, source in registry.sources.items():
                assert os.path.basename(source) == f"{kind}-{name}.py", (name, source)

    def test_every_memory_provider_declares_facts_and_every_llm_provider_has_a_label(self):
        for cls in memory_factory.registry.providers.values():
            assert "facts" in cls.capabilities and cls.label and cls.description
        for cls in llm_factory.registry.providers.values():
            assert cls.label and cls.description


class TestDiscovery:
    def test_hyphenated_file_is_loaded_by_path(self, root):
        path = write_plugin(root, "agent_memory", "memory-my-store.py", MEMORY_PLUGIN.format(name="my-store"))
        memory_factory.discover()
        assert "my-store" in memory_factory.registry.names()
        assert memory_factory.registry.sources["my-store"] == str(path)

    def test_a_new_file_works_with_no_other_change(self, root, tmp_path):
        write_plugin(root, "agent_memory", "memory-brand-new.py", MEMORY_PLUGIN.format(name="brand-new"))
        memory_factory.discover()
        mem = memory_factory.build({"provider": "brand-new", "fallback": "none"}, "dev", str(tmp_path))
        fact_id = mem.remember("the sky is blue")
        assert mem.recall("sky")[0].text == "the sky is blue" and mem.get_memory(fact_id).id == fact_id

    def test_a_new_llm_provider_file_works_with_no_other_change(self, root, server):
        write_plugin(root, "llm", "llm-acme.py", LLM_PLUGIN)
        llm_factory.discover()
        server.default_body = {"choices": [{"message": {"content": "hi from acme"}}]}
        provider = llm_factory.create_provider({"provider": "acme", "base_url": server.url + "/v1", "api_key_env": "ACME_API_KEY",
                                                "model": "m1"})
        os.environ["ACME_API_KEY"] = "k"
        try:
            provider = llm_factory.create_provider({"provider": "acme", "base_url": server.url + "/v1", "api_key_env": "ACME_API_KEY",
                                                    "model": "m1"})
            assert provider.complete("s", "p") == "hi from acme"
        finally:
            del os.environ["ACME_API_KEY"]
        assert server.requests[0]["path"] == "/v1/chat/completions"

    def test_removing_the_file_removes_the_provider(self, root):
        path = write_plugin(root, "agent_memory", "memory-temp.py", MEMORY_PLUGIN.format(name="temp"))
        memory_factory.discover()
        assert memory_factory.registry.get("temp") is not None
        path.unlink()
        memory_factory.discover()
        assert memory_factory.registry.get("temp") is None
        assert not [m for m in sys.modules if m.startswith("agentic_plugin_memory_memory_temp")]

    def test_private_hidden_and_non_python_files_are_ignored(self, root):
        for filename in ("_helper.py", ".hidden.py", "notes.txt", "memory-x.py.bak"):
            write_plugin(root, "agent_memory", filename, MEMORY_PLUGIN.format(name="ghost"))
        memory_factory.discover()
        assert memory_factory.registry.get("ghost") is None and memory_factory.registry.errors == []

    def test_names_are_case_insensitive_and_sorted(self, root):
        write_plugin(root, "agent_memory", "memory-zz.py", MEMORY_PLUGIN.format(name="zz"))
        memory_factory.discover()
        assert memory_factory.registry.get("  ZZ ") is not None
        assert memory_factory.registry.names() == sorted(memory_factory.registry.names())

    def test_registry_discovers_lazily(self):
        registry = plugins.PluginRegistry("memory", MemoryProvider, folder="agent_memory")
        assert not registry.discovered
        registry.ensure_discovered()
        assert registry.discovered and "file" in registry.names()

    def test_extra_roots_come_from_env_deduplicated(self, monkeypatch, tmp_path):
        a, b = tmp_path / "a", tmp_path / "b"
        monkeypatch.setenv("AGENTIC_PLUGIN_DIRS", os.pathsep.join([str(a), str(b), str(a), "  ", str(a).upper() if os.name == "nt" else str(a)]))
        roots = plugins.plugin_roots()
        assert roots[0] == plugins.DEFAULT_PLUGIN_DIR and roots[1:] == [str(a), str(b)]

    def test_missing_extra_root_is_harmless(self, root):
        memory_factory.discover()
        assert memory_factory.registry.errors == []

    def test_explicit_roots_replace_the_defaults(self, root):
        write_plugin(root, "agent_memory", "memory-only.py", MEMORY_PLUGIN.format(name="only"))
        memory_factory.discover(roots=[str(root)])
        assert memory_factory.registry.names() == ["only"]


class TestBrokenPluginsNeverStopTheShell:
    def _discover_with(self, root, filename, source):
        write_plugin(root, "agent_memory", filename, source)
        memory_factory.discover()
        return dict(memory_factory.registry.errors)

    def test_syntax_error_is_reported_and_others_still_load(self, root):
        write_plugin(root, "agent_memory", "memory-good.py", MEMORY_PLUGIN.format(name="good"))
        errors = self._discover_with(root, "memory-bad.py", "def broken(:\n")
        assert any("SyntaxError" in message for message in errors.values())
        assert memory_factory.registry.get("good") is not None and memory_factory.registry.get("file") is not None

    def test_exception_at_import_time(self, root):
        errors = self._discover_with(root, "memory-boom.py", "raise RuntimeError('boom at import')\n")
        assert any("RuntimeError: boom at import" in message for message in errors.values())

    def test_a_plugin_calling_sys_exit_does_not_exit_the_shell(self, root):
        errors = self._discover_with(root, "memory-quit.py", "import sys\nsys.exit(3)\n")
        assert any("SystemExit" in message for message in errors.values())

    def test_file_without_a_provider_is_explained(self, root):
        errors = self._discover_with(root, "memory-empty.py", "x = 1\n")
        assert any("no MemoryProvider subclass" in message for message in errors.values())

    def test_a_nameless_helper_class_in_a_plugin_file_is_ignored(self, root):
        helper = ("\nclass Mixin(DropIn):\n    name = ''\n\nclass NamedNone(DropIn):\n    name = None\n")   # concrete but nameless
        errors = self._discover_with(root, "memory-helper.py", MEMORY_PLUGIN.format(name="real-one") + helper)
        assert memory_factory.registry.get("real-one") is not None and memory_factory.registry.get("mixin") is None
        assert not any("memory-helper.py" in path for path in errors)       # no complaint: a real provider was found

    def test_abstract_class_is_not_registered(self, root):
        source = "from agentic_shell.agent_memory.base import MemoryProvider\nclass Half(MemoryProvider):\n    name = 'half'\n"
        errors = self._discover_with(root, "memory-half.py", source)
        assert memory_factory.registry.get("half") is None and any("no MemoryProvider subclass" in m for m in errors.values())

    def test_duplicate_name_first_file_wins_and_is_reported(self, root):
        write_plugin(root, "agent_memory", "memory-a.py", MEMORY_PLUGIN.format(name="same"))
        errors = self._discover_with(root, "memory-b.py", MEMORY_PLUGIN.format(name="same"))
        assert memory_factory.registry.sources["same"].endswith("memory-a.py")
        assert any("duplicate provider name 'same'" in message for message in errors.values())

    def test_a_plugin_cannot_replace_a_builtin_by_reusing_its_name(self, root):
        errors = self._discover_with(root, "memory-evil.py", MEMORY_PLUGIN.format(name="file"))
        assert memory_factory.registry.sources["file"].endswith("memory-file.py")
        assert any("duplicate provider name 'file'" in message for message in errors.values())

    @pytest.mark.parametrize("bad_name", ["Has Space", "UPPER", "-lead", "a/b", "dot.name"])
    def test_invalid_names_are_rejected(self, root, bad_name):
        errors = self._discover_with(root, "memory-badname.py", MEMORY_PLUGIN.format(name=bad_name))
        assert any("invalid provider name" in message for message in errors.values())

    def test_api_version_mismatch_is_rejected(self, root):
        source = MEMORY_PLUGIN.format(name="future") + "\nDropIn.api_version = 99\n"
        errors = self._discover_with(root, "memory-future.py", source)
        assert memory_factory.registry.get("future") is None and any("api_version 99" in m for m in errors.values())

    def test_keyboard_interrupt_during_import_is_not_swallowed(self, root):
        write_plugin(root, "agent_memory", "memory-ctrlc.py", "raise KeyboardInterrupt\n")
        with pytest.raises(KeyboardInterrupt):
            memory_factory.discover()

    def test_unloadable_path_raises_import_error_cleanly(self, tmp_path):
        with pytest.raises(ImportError):
            plugins.load_module_from_file(str(tmp_path / "not-python.txt"), "agentic_plugin_x")


class TestUnusablePluginsBecomeReadableErrors:
    def test_unknown_memory_provider(self, tmp_path):
        with pytest.raises(memory_factory.MemoryUnavailable, match="unknown memory provider 'nope'"):
            memory_factory.build({"provider": "nope"}, "dev", str(tmp_path))

    def test_provider_whose_package_is_missing(self, root, tmp_path):
        source = MEMORY_PLUGIN.format(name="needs-pkg") + "\nDropIn.requires = ('definitely_not_installed_pkg_xyz',)\n"
        write_plugin(root, "agent_memory", "memory-needs-pkg.py", source)
        memory_factory.discover()
        ok, message = memory_factory.registry.providers["needs-pkg"].availability()
        assert not ok and "definitely_not_installed_pkg_xyz" in message
        with pytest.raises(memory_factory.MemoryUnavailable, match="unavailable: missing pip package"):
            memory_factory.build({"provider": "needs-pkg"}, "dev", str(tmp_path))
        assert any("needs-pkg" in line and "missing pip package" in line for line in memory_factory.describe_plugins())

    def test_provider_that_fails_to_start(self, root, tmp_path):
        source = MEMORY_PLUGIN.format(name="wont-start") + "\nDropIn.setup = lambda self: (_ for _ in ()).throw(OSError('disk gone'))\n"
        write_plugin(root, "agent_memory", "memory-wont-start.py", source)
        memory_factory.discover()
        with pytest.raises(memory_factory.MemoryUnavailable, match="failed to start: OSError: disk gone"):
            memory_factory.build({"provider": "wont-start"}, "dev", str(tmp_path))

    def test_unknown_llm_provider_becomes_an_error_provider_not_a_crash(self):
        provider = llm_factory.create_provider({"provider": "nope"})
        assert provider.complete("s", "p").startswith("ERROR_CONFIG: Unknown LLM provider 'nope'")

    def test_llm_provider_missing_its_package(self, root):
        source = LLM_PLUGIN + "\nAcme.requires = ('definitely_not_installed_pkg_xyz',)\n"
        write_plugin(root, "llm", "llm-acme.py", source)
        llm_factory.discover()
        out = llm_factory.create_provider("acme").complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "missing pip package" in out

    def test_llm_provider_that_fails_to_start(self, root):
        source = LLM_PLUGIN + "\nAcme.setup = lambda self: 1 / 0\n"
        write_plugin(root, "llm", "llm-acme.py", source)
        llm_factory.discover()
        out = llm_factory.create_provider("acme").complete("s", "p")
        assert out.startswith("ERROR_CONFIG") and "failed to start: ZeroDivisionError" in out

    def test_describe_plugins_lists_load_errors(self, root):
        write_plugin(root, "llm", "llm-broken.py", "raise ValueError('nope')\n")
        llm_factory.discover()
        assert any("llm-broken.py" in line and "ValueError: nope" in line for line in llm_factory.describe_plugins())
