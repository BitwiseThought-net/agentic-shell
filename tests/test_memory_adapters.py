"""Adapters for hosted / third-party memory services: Mem0, Zep, Letta, Cognee.

These services can't run in CI, so each is tested two ways:
  1. against a functional fake of the SDK that mimics the service (including per-agent scoping), and
  2. when the REAL SDK is installed, every call the adapter made is bound to the real method signature, which
     proves the adapter only passes arguments the real SDK accepts (this is what catches API drift).
"""
import asyncio
import enum
import importlib
import importlib.machinery
import inspect
import itertools
import sys
import types
import warnings
from types import SimpleNamespace as NS

import pytest

from agentic_shell import agent_memory as memory_factory
from agentic_shell.agent_memory.base import MemoryContext

# Resolve the real SDKs now, before any test injects a fake module under the same name.
REAL = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for _name in ("mem0", "zep_cloud.client", "letta_client", "cognee"):
        try:
            REAL[_name] = importlib.import_module(_name)
        except Exception:   # not installed (CI) or unusable here
            REAL[_name] = None

# Real clients import their sub-resources lazily, so touch every path we will need NOW, before any fake exists.
REAL_CLIENTS = {}
_PRIME = {
    "zep_cloud.client": ("zep", lambda m: m.Zep(api_key="x"),
                         ["graph.list", "graph.create", "graph.delete", "graph.search_episodes", "graph.episode.add",
                          "graph.episode.list", "graph.episode.get", "graph.episode.delete"]),
    "letta_client": ("letta", lambda m: m.Letta(base_url="http://localhost:8283"),
                     ["agents.list", "agents.create", "agents.delete", "agents.passages.create", "agents.passages.search",
                      "agents.passages.list", "agents.passages.delete"]),
}
for _module, (_key, _make, _paths) in _PRIME.items():
    if REAL[_module] is not None:
        try:
            _client = _make(REAL[_module])
            for _path in _paths:
                _obj = _client
                for _part in _path.split("."):
                    _obj = getattr(_obj, _part)
            REAL_CLIENTS[_key] = _client
        except Exception:
            REAL[_module] = None   # unusable here: the binding test will skip

CALLS = []      # (sdk, path, args, kwargs) recorded by the fakes
_ids = itertools.count(1)


def rec(sdk, path, *args, **kwargs):
    CALLS.append((sdk, path, args, kwargs))


def keyword_hits(query, text):
    return len(set(query.lower().split()) & set(text.lower().split()))


def install(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    parent, _, child = name.rpartition(".")
    if parent:
        monkeypatch.setattr(sys.modules[parent], child, module, raising=False)
    return module


@pytest.fixture(autouse=True)
def reset_calls():
    CALLS.clear()


@pytest.fixture
def ctx(tmp_path):
    memory_factory.registry.ensure_discovered()
    return MemoryContext(base_dir=str(tmp_path), default_dir=str(tmp_path / "mem"))


def provider(kind, agent, options, ctx):
    return memory_factory.registry.providers[kind](agent, options, ctx)


def assert_calls_bind(sdk, resolve):
    """Every recorded call for `sdk` must bind to the real SDK's signature (skipped if the SDK is absent)."""
    calls = [c for c in CALLS if c[0] == sdk]
    assert calls, "the adapter made no recorded SDK calls"
    for _, path, args, kwargs in calls:
        target, extra = resolve(path)
        try:
            inspect.signature(target).bind(*extra, *args, **kwargs)
        except TypeError as error:
            pytest.fail(f"{sdk}.{path}{args}{kwargs} does not fit the real SDK signature: {error}")


# ======================================================================== Mem0
class _Mem0Base:
    sdk = "mem0"

    def __init__(self, *args, **kwargs):
        self.store = {}
        type(self).instances.append(self)

    def _out(self, r, score=0.0):
        return {**r, "score": score}

    def add(self, messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, infer=True):
        rec("mem0", "add", messages, user_id=user_id, agent_id=agent_id, metadata=metadata, infer=infer)
        memory_id = f"m{next(_ids)}"
        self.store[memory_id] = {"id": memory_id, "memory": messages, "user_id": user_id, "agent_id": agent_id,
                                 "metadata": dict(metadata or {}), "created_at": "2026-01-01T00:00:00"}
        return {"results": [{"id": memory_id, "memory": messages, "event": "ADD"}]}

    def _scoped(self, filters):
        user = (filters or {}).get("user_id")
        return [r for r in self.store.values() if user is None or r["user_id"] == user]

    def search(self, query, *, top_k=20, filters=None, threshold=None):
        rec("mem0", "search", query, top_k=top_k, filters=filters)
        hits = [(keyword_hits(query, r["memory"]), r) for r in self._scoped(filters)]
        return {"results": [self._out(r, s) for s, r in sorted(hits, key=lambda t: -t[0]) if s][:top_k]}

    def get_all(self, *, filters=None, top_k=20):
        rec("mem0", "get_all", filters=filters, top_k=top_k)
        return {"results": [self._out(r) for r in self._scoped(filters)][:top_k]}

    def get(self, memory_id):
        rec("mem0", "get", memory_id)
        return self.store.get(memory_id)

    def update(self, memory_id, text=None, metadata=None):
        rec("mem0", "update", memory_id, text=text)
        self.store[memory_id]["memory"] = text
        return {"message": "ok"}

    def delete(self, memory_id):
        rec("mem0", "delete", memory_id)
        self.store.pop(memory_id, None)


class FakeMem0Memory(_Mem0Base):
    instances = []

    @classmethod
    def from_config(cls, config):
        rec("mem0", "from_config", config)
        instance = cls()
        instance.config = config
        return instance

    def delete_all(self, user_id=None, agent_id=None, run_id=None):
        rec("mem0", "delete_all", user_id=user_id)
        for key in [k for k, r in self.store.items() if r["user_id"] == user_id]:
            del self.store[key]


class FakeMem0Client(_Mem0Base):
    instances = []

    def __init__(self, api_key=None, **kwargs):
        super().__init__()
        self.api_key = api_key

    def delete_all(self, *, filters=None):
        rec("mem0", "delete_all", filters=filters)
        for key in [k for k, r in self.store.items() if r["user_id"] == (filters or {}).get("user_id")]:
            del self.store[key]


@pytest.fixture
def mem0_fake(monkeypatch):
    FakeMem0Memory.instances, FakeMem0Client.instances = [], []
    shared = {}

    class SharedMemory(FakeMem0Memory):
        def __init__(self, *a, **k):
            super().__init__()
            self.store = shared   # two agents on ONE backend

    class SharedClient(FakeMem0Client):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.store = shared

    install(monkeypatch, "mem0", Memory=SharedMemory, MemoryClient=SharedClient)
    return shared


class TestMem0:
    def test_lifecycle(self, mem0_fake, ctx):
        mem = provider("mem0", "dev", {}, ctx)
        a = mem.remember("the build uses python and pytest", {"source": "user"})
        b = mem.remember("deploys happen on fridays")
        assert a and b and [r.text for r in mem.list_memories()] == ["the build uses python and pytest", "deploys happen on fridays"]
        found = mem.recall("python build", 5)
        assert found[0].id == a and found[0].score > 0 and found[0].metadata == {"source": "user"}   # internal key hidden
        assert mem.get_memory(a).text == "the build uses python and pytest"
        assert mem.update_memory(a, "the build uses uv") == a and mem.get_memory(a).text == "the build uses uv"
        assert mem.forget(b) is True and mem.forget(b) is False
        mem.clear()
        assert mem.list_memories() == []

    def test_facts_are_stored_verbatim_not_rewritten_by_an_llm(self, mem0_fake, ctx):
        provider("mem0", "dev", {}, ctx).remember("exact words")
        assert [c for c in CALLS if c[1] == "add"][0][3]["infer"] is False

    def test_each_agent_is_scoped_and_cannot_touch_anothers_memories(self, mem0_fake, ctx):
        alpha, beta = provider("mem0", "alpha", {}, ctx), provider("mem0", "beta", {}, ctx)
        a_id = alpha.remember("alpha secret about atlas")
        assert beta.list_memories() == [] and beta.recall("atlas") == []
        assert beta.get_memory(a_id) is None and beta.update_memory(a_id, "hacked") is None and beta.forget(a_id) is False
        assert alpha.get_memory(a_id).text == "alpha secret about atlas"
        beta.remember("beta fact")
        alpha.clear()
        assert [r.text for r in beta.list_memories()] == ["beta fact"]

    def test_ownership_check_falls_back_to_the_metadata_marker(self, mem0_fake, ctx):
        mem = provider("mem0", "dev", {}, ctx)
        fact = mem.remember("x")
        mem0_fake[fact].pop("user_id")             # a service that does not echo user_id back
        assert mem.get_memory(fact).text == "x"
        mem0_fake[fact]["metadata"].pop("agentic_namespace")
        assert mem.get_memory(fact) is None        # nothing proves ownership -> deny

    def test_odd_results_are_tolerated(self, mem0_fake, ctx):
        mem = provider("mem0", "dev", {}, ctx)
        assert mem.remember("x") and mem._items([{"id": 1}, 5, None]) == [{"id": 1}] and mem._items(None) == []
        assert mem._items({"results": [{"id": 2}]}) == [{"id": 2}]
        assert not mem._owned(None)

    def test_platform_client_is_used_when_an_api_key_variable_is_named(self, mem0_fake, ctx, monkeypatch):
        monkeypatch.setenv("MY_MEM0_KEY", "secret")
        mem = provider("mem0", "dev", {"api_key_env": "MY_MEM0_KEY"}, ctx)
        assert type(mem.client).__mro__[1] is FakeMem0Client and mem.client.api_key == "secret"
        mem.remember("x")
        mem.clear()                                 # the platform client wants filters=, not user_id=
        assert [c for c in CALLS if c[1] == "delete_all"][0][3] == {"filters": {"user_id": "agentic-shell:dev"}}

    def test_self_hosted_config_is_passed_through(self, mem0_fake, ctx):
        mem = provider("mem0", "dev", {"config": {"vector_store": {"provider": "qdrant"}}}, ctx)
        assert mem.client.config == {"vector_store": {"provider": "qdrant"}}

    def test_only_facts_so_the_factory_adds_the_file_fallback(self, mem0_fake, ctx, tmp_path):
        mem = memory_factory.build({"provider": "mem0"}, "dev", str(tmp_path), default_dir=str(tmp_path / "mem"))
        assert mem.primary.name == "mem0" and mem.fallback.name == "file"
        mem.append_event("tool", "- ran")
        assert (tmp_path / "mem" / "agent_log" / "dev.md").exists()

    @pytest.mark.skipif(REAL["mem0"] is None, reason="mem0ai is not installed")
    def test_every_call_fits_the_real_mem0_signatures(self, mem0_fake, ctx, monkeypatch):
        RealMemory, RealClient = REAL["mem0"].Memory, REAL["mem0"].MemoryClient
        for options, real in (({}, RealMemory), ({"api_key_env": "K"}, RealClient)):
            monkeypatch.setenv("K", "x")
            CALLS.clear()
            mem = provider("mem0", "dev", options, ctx)
            fact = mem.remember("a b c")
            mem.recall("a", 3)
            mem.list_memories(10)
            mem.get_memory(fact)
            mem.update_memory(fact, "d")
            mem.forget(fact)
            mem.clear()
            assert_calls_bind("mem0", lambda path, real=real: (getattr(real, path), (None,)))


# ======================================================================== Zep
class FakeZep:
    def __init__(self, api_key=None, base_url=None, **kwargs):
        rec("zep", "client", api_key=api_key, base_url=base_url)
        self.api_key = api_key
        self.graph = _Graph(self)


class _Graph:
    graphs, episodes = {}, {}

    def __init__(self, client):
        self.episode = _Episode(self)

    def list(self, *, search=None, page_size=None, **kw):
        rec("zep", "graph.list", search=search, page_size=page_size)
        return iter([g for g in self.graphs.values() if search is None or search in g.name])

    def create(self, *, name=None, description=None, **kw):
        rec("zep", "graph.create", name=name, description=description)
        graph = NS(uuid_=f"g{next(_ids)}", name=name)
        self.graphs[graph.uuid_] = graph
        self.episodes[graph.uuid_] = {}
        return graph

    def delete(self, graph_uuid, **kw):
        rec("zep", "graph.delete", graph_uuid)
        self.graphs.pop(graph_uuid, None)
        self.episodes.pop(graph_uuid, None)

    def search_episodes(self, graph_uuid, *, query, page_size=None, **kw):
        rec("zep", "graph.search_episodes", graph_uuid, query=query, page_size=page_size)
        hits = [(keyword_hits(query, e.content), e) for e in self.episodes[graph_uuid].values()]
        return iter([NS(**{**vars(e), "score": s}) for s, e in sorted(hits, key=lambda t: -t[0]) if s])


class _Episode:
    def __init__(self, graph):
        self.graph = graph

    def add(self, graph_uuid, *, data, type=None, metadata=None, source_description=None, **kw):
        rec("zep", "graph.episode.add", graph_uuid, data=data, type=type, metadata=metadata, source_description=source_description)
        episode = NS(uuid_=f"e{next(_ids)}", content=data, metadata=metadata, created_at="2026-01-01", score=None)
        self.graph.episodes[graph_uuid][episode.uuid_] = episode
        return NS(episode=episode)

    def list(self, graph_uuid, *, page_size=None, order_by=None, order=None, **kw):
        rec("zep", "graph.episode.list", graph_uuid, page_size=page_size, order_by=order_by, order=order)
        return iter(list(self.graph.episodes[graph_uuid].values()))

    def get(self, graph_uuid, episode_uuid, **kw):
        rec("zep", "graph.episode.get", graph_uuid, episode_uuid)
        return self.graph.episodes[graph_uuid][episode_uuid]

    def delete(self, graph_uuid, episode_uuid, **kw):
        rec("zep", "graph.episode.delete", graph_uuid, episode_uuid)
        del self.graph.episodes[graph_uuid][episode_uuid]


@pytest.fixture
def zep_fake(monkeypatch):
    _Graph.graphs, _Graph.episodes = {}, {}
    install(monkeypatch, "zep_cloud")
    install(monkeypatch, "zep_cloud.client", Zep=FakeZep)


class TestZep:
    def test_lifecycle_each_agent_gets_its_own_graph(self, zep_fake, ctx):
        mem = provider("zep", "dev", {}, ctx)
        a = mem.remember("the staging server is atlas", {"source": "user"})
        b = mem.remember("deploys happen on fridays")
        assert [r.text for r in mem.list_memories()] == ["the staging server is atlas", "deploys happen on fridays"]
        assert mem.recall("atlas server", 5)[0].id == a
        assert mem.get_memory(a).metadata == {"source": "user"} and mem.get_memory("nope") is None
        assert mem.forget(b) is True and mem.forget(b) is False
        mem.clear()
        assert mem.list_memories() == [] and _Graph.graphs and len(_Graph.graphs) == 1   # cleared graph is re-created lazily

    def test_update_is_delete_plus_add_so_the_id_changes_but_metadata_is_kept(self, zep_fake, ctx):
        mem = provider("zep", "dev", {}, ctx)
        old = mem.remember("v1", {"k": "v"})
        new = mem.update_memory(old, "v2")
        assert new and new != old and mem.get_memory(old) is None
        assert mem.get_memory(new).text == "v2" and mem.get_memory(new).metadata == {"k": "v"}
        assert mem.update_memory("ghost", "x") is None

    def test_graphs_are_found_by_name_and_agents_are_isolated(self, zep_fake, ctx):
        alpha, beta = provider("zep", "alpha", {}, ctx), provider("zep", "beta", {}, ctx)
        fact = alpha.remember("alpha only")
        assert beta.list_memories() == [] and beta.recall("alpha") == [] and beta.get_memory(fact) is None
        assert beta.forget(fact) is False
        again = provider("zep", "alpha", {}, ctx)                       # a fresh shell session finds the same graph
        assert [r.text for r in again.list_memories()] == ["alpha only"] and len(_Graph.graphs) == 2

    def test_key_and_self_hosted_url_come_from_options(self, zep_fake, ctx, monkeypatch):
        monkeypatch.setenv("MY_ZEP", "zk")
        mem = provider("zep", "dev", {"api_key_env": "MY_ZEP", "base_url": "http://localhost:8000"}, ctx)
        assert mem.client.api_key == "zk" and CALLS[0][3] == {"api_key": "zk", "base_url": "http://localhost:8000"}

    def test_clear_before_any_use_finds_the_existing_graph(self, zep_fake, ctx):
        provider("zep", "dev", {}, ctx).remember("x")
        provider("zep", "dev", {}, ctx).clear()
        assert _Graph.graphs == {}

    def test_health(self, zep_fake, ctx):
        assert provider("zep", "dev", {}, ctx).health() == (True, "Zep reachable")

    def test_health_reports_failures(self, zep_fake, ctx, monkeypatch):
        mem = provider("zep", "dev", {}, ctx)
        monkeypatch.setattr(mem.client.graph, "list", lambda **kw: (_ for _ in ()).throw(ConnectionError("down")))
        ok, message = mem.health()
        assert ok is False and "ConnectionError: down" in message

    def test_recall_and_list_respect_the_limit(self, zep_fake, ctx):
        mem = provider("zep", "dev", {}, ctx)
        for i in range(5):
            mem.remember(f"fact number {i}")
        assert len(mem.list_memories(2)) == 2 and len(mem.recall("fact", 3)) == 3

    @pytest.mark.skipif(REAL["zep_cloud.client"] is None, reason="zep-cloud is not installed")
    def test_every_call_fits_the_real_zep_signatures(self, zep_fake, ctx):
        mem = provider("zep", "dev", {"base_url": "http://localhost:8000"}, ctx)
        fact = mem.remember("a b c", {"k": 1})
        mem.recall("a", 3)
        mem.list_memories(10)
        mem.get_memory(fact)
        mem.update_memory(fact, "d")
        mem.forget(mem.list_memories()[0].id)
        mem.clear()
        real = REAL_CLIENTS["zep"]

        def resolve(path):
            if path == "client":
                return REAL["zep_cloud.client"].Zep.__init__, (None,)
            target = real
            for part in path.split("."):
                target = getattr(target, part)
            return target, ()
        assert_calls_bind("zep", resolve)


# ======================================================================== Letta
class FakeLetta:
    agents_db, passages_db = {}, {}

    def __init__(self, base_url=None, api_key=None, **kw):
        rec("letta", "client", base_url=base_url, api_key=api_key)
        self.base_url, self.api_key = base_url, api_key
        self.agents = _LettaAgents()


class _LettaAgents:
    def __init__(self):
        self.passages = _LettaPassages()

    def list(self, *, name=None, limit=None, **kw):
        rec("letta", "agents.list", name=name, limit=limit)
        return NS(items=[a for a in FakeLetta.agents_db.values() if name is None or a.name == name][:limit])

    def create(self, *, name=None, model=None, embedding=None, memory_blocks=None, **kw):
        rec("letta", "agents.create", name=name, model=model, embedding=embedding, memory_blocks=memory_blocks)
        agent = NS(id=f"a{next(_ids)}", name=name)
        FakeLetta.agents_db[agent.id] = agent
        FakeLetta.passages_db[agent.id] = {}
        return agent

    def delete(self, agent_id, **kw):
        rec("letta", "agents.delete", agent_id)
        FakeLetta.agents_db.pop(agent_id, None)
        FakeLetta.passages_db.pop(agent_id, None)


class _LettaPassages:
    def create(self, agent_id, *, text, tags=None, **kw):
        rec("letta", "agents.passages.create", agent_id, text=text, tags=tags)
        passage = NS(id=f"p{next(_ids)}", text=text, created_at="2026-01-01")
        FakeLetta.passages_db[agent_id][passage.id] = passage
        return [passage]

    def search(self, agent_id, *, query, top_k=None, **kw):
        rec("letta", "agents.passages.search", agent_id, query=query, top_k=top_k)
        hits = [(keyword_hits(query, p.text), p) for p in FakeLetta.passages_db[agent_id].values()]
        return NS(results=[NS(id=p.id, content=p.text) for s, p in sorted(hits, key=lambda t: -t[0]) if s])

    def list(self, agent_id, *, limit=None, **kw):
        rec("letta", "agents.passages.list", agent_id, limit=limit)
        return list(FakeLetta.passages_db[agent_id].values())

    def delete(self, memory_id, *, agent_id, **kw):
        rec("letta", "agents.passages.delete", memory_id, agent_id=agent_id)
        del FakeLetta.passages_db[agent_id][memory_id]


@pytest.fixture
def letta_fake(monkeypatch):
    FakeLetta.agents_db, FakeLetta.passages_db = {}, {}
    install(monkeypatch, "letta_client", Letta=FakeLetta)


LETTA_OPTS = {"model": "openai/some-model", "embedding": "openai/some-embedding"}


class TestLetta:
    def test_lifecycle(self, letta_fake, ctx):
        mem = provider("letta", "dev", LETTA_OPTS, ctx)
        a = mem.remember("the staging server is atlas")
        b = mem.remember("deploys happen on fridays")
        assert [r.text for r in mem.list_memories()] == ["the staging server is atlas", "deploys happen on fridays"]
        assert mem.recall("atlas", 5)[0].text == "the staging server is atlas" and mem.recall("atlas", 5)[0].id == a
        assert mem.get_memory(b).text == "deploys happen on fridays" and mem.get_memory("zzz") is None
        assert mem.forget(b) is True and mem.forget(b) is False
        mem.clear()
        assert FakeLetta.agents_db == {}

    def test_one_letta_agent_per_shell_agent_and_it_is_reused(self, letta_fake, ctx):
        provider("letta", "alpha", LETTA_OPTS, ctx).remember("a")
        again = provider("letta", "alpha", {}, ctx)                 # model/embedding only needed on first creation
        beta = provider("letta", "beta", LETTA_OPTS, ctx)
        assert [r.text for r in again.list_memories()] == ["a"] and beta.list_memories() == []
        assert sorted(a.name for a in FakeLetta.agents_db.values()) == ["agentic-shell:alpha", "agentic-shell:beta"]

    def test_creating_the_agent_needs_model_and_embedding(self, letta_fake, ctx):
        mem = provider("letta", "dev", {}, ctx)
        with pytest.raises(ValueError, match="options.model and options.embedding"):
            mem.remember("x")

    def test_update_recreates_the_passage_and_missing_ones_are_none(self, letta_fake, ctx):
        mem = provider("letta", "dev", LETTA_OPTS, ctx)
        old = mem.remember("v1")
        new = mem.update_memory(old, "v2")
        assert new != old and mem.get_memory(old) is None and mem.get_memory(new).text == "v2"
        assert mem.update_memory("ghost", "x") is None

    def test_a_plain_iterable_page_without_items_is_understood(self, letta_fake, ctx, monkeypatch):
        mem = provider("letta", "dev", LETTA_OPTS, ctx)
        mem.remember("first")                                     # creates the Letta agent
        agent = list(FakeLetta.agents_db.values())
        again = provider("letta", "dev", LETTA_OPTS, ctx)
        monkeypatch.setattr(again.client.agents, "list", lambda **kw: iter(agent))   # no .items attribute
        assert [r.text for r in again.list_memories()] == ["first"]

    def test_clear_with_no_agent_is_a_noop(self, letta_fake, ctx):
        provider("letta", "dev", LETTA_OPTS, ctx).clear()
        assert FakeLetta.agents_db == {}

    def test_server_and_key_options(self, letta_fake, ctx, monkeypatch):
        monkeypatch.setenv("LETTA_BASE_URL", "http://letta.test:8283")
        monkeypatch.setenv("LETTA_API_KEY", "lk")
        mem = provider("letta", "dev", {}, ctx)
        assert (mem.client.base_url, mem.client.api_key) == ("http://letta.test:8283", "lk")
        other = provider("letta", "dev", {"base_url": "http://elsewhere.test", "api_key_env": "NOPE"}, ctx)
        assert other.client.base_url == "http://elsewhere.test" and other.client.api_key is None

    @pytest.mark.skipif(REAL["letta_client"] is None, reason="letta-client is not installed")
    def test_every_call_fits_the_real_letta_signatures(self, letta_fake, ctx):
        mem = provider("letta", "dev", LETTA_OPTS, ctx)
        fact = mem.remember("a b c")
        mem.recall("a", 3)
        mem.list_memories(10)
        mem.update_memory(fact, "d")
        mem.forget(mem.list_memories()[0].id)
        mem.clear()
        real = REAL_CLIENTS["letta"]

        def resolve(path):
            if path == "client":
                return REAL["letta_client"].Letta.__init__, (None,)
            target = real
            for part in path.split("."):
                target = getattr(target, part)
            return target, ()
        assert_calls_bind("letta", resolve)


# ======================================================================== Cognee
class FakeSearchType(enum.Enum):
    CHUNKS = "CHUNKS"


@pytest.fixture
def cognee_fake(monkeypatch):
    data = {}

    async def add(data_, dataset_name=None, **kw):
        rec("cognee", "add", data_, dataset_name=dataset_name)
        data.setdefault(dataset_name, []).append(data_)

    async def cognify(datasets=None, **kw):
        rec("cognee", "cognify", datasets=datasets)

    async def search(query_text, query_type=None, datasets=None, top_k=10, **kw):
        rec("cognee", "search", query_text, query_type=query_type, datasets=datasets, top_k=top_k)
        texts = [t for ds in (datasets or []) for t in data.get(ds, [])]
        return [{"text": t} for t in texts if keyword_hits(query_text, t)][:top_k] + ["bare string hit"] * (query_text == "weird")

    async def forget(*, dataset=None, **kw):
        rec("cognee", "forget", dataset=dataset)
        data.pop(dataset, None)

    install(monkeypatch, "cognee", add=add, cognify=cognify, search=search, forget=forget, SearchType=FakeSearchType)
    return data


class TestCognee:
    def test_remember_recall_and_clear(self, cognee_fake, ctx):
        mem = provider("cognee", "dev", {}, ctx)
        fact_id = mem.remember("the staging server is atlas")
        mem.remember("unrelated plants")
        found = mem.recall("atlas", 5)
        assert [r.text for r in found] == ["the staging server is atlas"] and found[0].id == fact_id   # marker stripped, id recovered
        assert [c[3]["datasets"] for c in CALLS if c[1] == "cognify"] == [["agentic-shell-dev"]] * 2
        mem.clear()
        assert mem.recall("atlas") == []

    def test_cognify_can_be_switched_off(self, cognee_fake, ctx):
        provider("cognee", "dev", {"cognify": False}, ctx).remember("x")
        assert not [c for c in CALLS if c[1] == "cognify"]

    def test_agents_use_separate_datasets(self, cognee_fake, ctx):
        provider("cognee", "alpha", {}, ctx).remember("alpha atlas")
        assert provider("cognee", "beta", {}, ctx).recall("atlas") == []
        assert set(cognee_fake) == {"agentic-shell-alpha"}

    def test_unmarked_and_non_dict_hits_still_come_back(self, cognee_fake, ctx):
        mem = provider("cognee", "dev", {}, ctx)
        assert [(r.id, r.text) for r in mem.recall("weird")] == [("", "bare string hit")]

    @pytest.mark.parametrize("call", [lambda m: m.list_memories(), lambda m: m.get_memory("x"),
                                      lambda m: m.update_memory("x", "y"), lambda m: m.forget("x")])
    def test_unsupported_operations_say_so(self, cognee_fake, ctx, call):
        with pytest.raises(NotImplementedError, match="Cognee"):
            call(provider("cognee", "dev", {}, ctx))

    def test_through_the_factory_unsupported_operations_degrade_gracefully(self, cognee_fake, tmp_path):
        mem = memory_factory.build({"provider": "cognee"}, "dev", str(tmp_path), default_dir=str(tmp_path / "mem"))
        assert mem.list_memories() == [] and mem.forget("x") is False and mem.failure_count == 2
        assert "NotImplementedError" in mem.errors[-1]

    @pytest.mark.skipif(REAL["cognee"] is None, reason="cognee is not installed")
    def test_every_call_fits_the_real_cognee_signatures(self, cognee_fake, ctx):
        mem = provider("cognee", "dev", {}, ctx)
        mem.remember("a b c")
        mem.recall("a", 3)
        mem.clear()
        real = REAL["cognee"]
        assert_calls_bind("cognee", lambda path: (getattr(real, path), ()))


class TestAvailabilityMessages:
    @pytest.mark.parametrize("kind,package", [("mem0", "mem0ai"), ("zep", "zep-cloud"), ("letta", "letta-client"),
                                              ("cognee", "cognee"), ("langgraph", "langgraph")])
    def test_missing_package_is_named(self, kind, package, monkeypatch):
        memory_factory.registry.ensure_discovered()
        cls = memory_factory.registry.providers[kind]
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        ok, message = cls.availability()
        assert not ok and package in message
