"""Drop-in plugin discovery, shared by the LLM-provider and memory-provider factories.

A plugin is a single ``.py`` file placed in ``<plugin root>/<folder>/`` (``plugins/llm/`` for LLM providers,
``plugins/agent_memory/`` for memory providers; the memory folder is not called ``memory`` so that the
``memory/`` entry in .gitignore, which is meant for runtime data, can never swallow source code). The default root is the project's ``plugins/`` folder; more roots can be added with the
``AGENTIC_PLUGIN_DIRS`` setting (separated by ``os.pathsep``). Files are loaded **by path**, so
hyphenated names such as ``memory-file.py`` work, and nothing has to be registered anywhere: dropping a
file in makes its provider available, deleting it removes the provider. A broken plugin never stops the
shell; its error is recorded and shown by ``shell:plugins``.

Trust model: plugin files are executed. Only place code you trust in a plugin folder, exactly as you
would with any other source file in the project.
"""
import hashlib
import importlib.util
import inspect
import os
import re
import sys

from .settings import setting

PLUGIN_API_VERSION = 1
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PLUGIN_DIR = os.path.join(PROJECT_DIR, "plugins")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def plugin_roots():
    """The default plugin folder plus any extra roots from AGENTIC_PLUGIN_DIRS."""
    roots = [DEFAULT_PLUGIN_DIR]
    for extra in str(setting("AGENTIC_PLUGIN_DIRS", "", env=True)).split(os.pathsep):
        extra = extra.strip()
        if extra:
            roots.append(os.path.abspath(os.path.expanduser(extra)))
    unique = []
    for root in roots:
        if os.path.normcase(root) not in [os.path.normcase(r) for r in unique]:
            unique.append(root)
    return unique


def load_module_from_file(path, module_name):
    """Imports one source file by path under a unique module name (registered in sys.modules)."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    return module


class PluginRegistry:
    """Finds provider classes (subclasses of ``base_class``) in the plugin folders of one kind."""

    def __init__(self, kind, base_class, folder=None):
        self.kind = kind
        self.folder = folder or kind     # the sub-folder searched in each plugin root
        self.base_class = base_class
        self.providers = {}   # name -> provider class
        self.sources = {}     # name -> source file
        self.errors = []      # (file, message)
        self.roots = []
        self.discovered = False
        self._loaded_modules = []

    def discover(self, roots=None):
        """(Re)scans the plugin folders. Safe to call repeatedly (used by ``shell:reload``)."""
        for module_name in self._loaded_modules:
            sys.modules.pop(module_name, None)
        self._loaded_modules = []
        self.providers.clear()
        self.sources.clear()
        self.errors.clear()
        self.roots = plugin_roots() if roots is None else [os.path.abspath(r) for r in roots]
        for root in self.roots:
            folder = os.path.join(root, self.folder)
            if not os.path.isdir(folder):
                continue
            for filename in sorted(os.listdir(folder)):
                if filename.endswith(".py") and not filename.startswith(("_", ".")):
                    self._load_file(os.path.join(folder, filename))
        self.discovered = True
        return self

    def ensure_discovered(self):
        if not self.discovered:
            self.discover()
        return self

    def _load_file(self, path):
        digest = hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:10]
        stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
        module_name = f"agentic_plugin_{self.kind}_{stem}_{digest}"
        try:
            module = load_module_from_file(path, module_name)
        except BaseException as error:  # a plugin must never take the shell down (incl. SystemExit)
            if isinstance(error, KeyboardInterrupt):
                raise
            self.errors.append((path, f"{type(error).__name__}: {error}"))
            return
        self._loaded_modules.append(module_name)
        found = False
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module_name or not issubclass(cls, self.base_class) or cls is self.base_class:
                continue
            if inspect.isabstract(cls):
                continue
            name = getattr(cls, "name", "")
            if not isinstance(name, str) or not name:
                continue
            found = True
            if not _NAME_RE.match(name):
                self.errors.append((path, f"invalid provider name {name!r} (use lower-case letters, digits, - and _)"))
            elif getattr(cls, "api_version", PLUGIN_API_VERSION) != PLUGIN_API_VERSION:
                self.errors.append((path, f"{name}: plugin api_version {cls.api_version} != {PLUGIN_API_VERSION}"))
            elif name in self.providers:
                self.errors.append((path, f"duplicate provider name {name!r} (already provided by {self.sources[name]})"))
            else:
                self.providers[name] = cls
                self.sources[name] = path
        if not found:
            self.errors.append((path, f"no {self.base_class.__name__} subclass with a non-empty `name` found"))

    def get(self, name):
        self.ensure_discovered()
        return self.providers.get(str(name).strip().lower())

    def names(self):
        self.ensure_discovered()
        return sorted(self.providers)
