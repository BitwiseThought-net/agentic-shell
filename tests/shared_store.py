"""A process-wide LangGraph InMemoryStore, standing in for a shared persistent store in tests
(reached through the `store_factory` option: "shared_store:get_store")."""
_STORE = None


def get_store():
    global _STORE
    if _STORE is None:
        from langgraph.store.memory import InMemoryStore
        _STORE = InMemoryStore()
    return _STORE


def reset():
    global _STORE
    _STORE = None
