"""Iris fork (PATCHES.md T8, Codex r1 P2b): a parked MCP server deregisters its tools, but the model's
schema keeps the names; a call gets a precise outage verdict, never "Unknown tool"."""
import json
import time
from types import SimpleNamespace

import pytest

from tools.mcp import handlers
from tools.mcp.models import _server_key, get_runtime_store
from tools.registry import registry

TOOL = "mcp__asana_iris_test__create_task"


@pytest.fixture
def store(monkeypatch):
    store = get_runtime_store()
    monkeypatch.setattr("tools.mcp.models._mcp_registry_scope", lambda: None)
    handlers._known_mcp_tool_owners.pop((None, TOOL), None)
    handlers._track_mcp_tool_server(TOOL, "asana_iris_test")
    handlers._forget_mcp_tool_server(TOOL)  # deregistration clears the live map only
    key = _server_key("asana_iris_test", None, current=False)
    yield store, key
    with store.lock:
        store.servers.pop(key, None)
        store.connect_retry_after.pop(key, None)
    handlers._known_mcp_tool_owners.pop((None, TOOL), None)


def _put(store, key, server):
    with store.lock:
        store.servers[key] = server


def _verdict():
    return json.loads(registry.dispatch(TOOL, {}))["error"]


def test_a_parked_servers_tool_is_an_outage_not_unknown(store):
    st, key = store
    _put(st, key, SimpleNamespace(_was_parked=True, session=None, _registered_tool_names=[]))
    out = _verdict()
    assert "Unknown tool" not in out and "parked" in out and "NOT a missing capability" in out


def test_backoff_names_the_wait(store):
    st, key = store
    _put(st, key, SimpleNamespace(_was_parked=False, session=None, _registered_tool_names=[]))
    with st.lock:
        st.connect_retry_after[key] = time.monotonic() + 42
    assert "backoff" in _verdict()


def test_reconnecting_says_retry_once(store):
    st, key = store
    _put(st, key, SimpleNamespace(_was_parked=False, session=None, _registered_tool_names=[]))
    assert "retry this call ONCE" in _verdict()


def test_a_connected_server_without_the_tool_says_do_not_retry(store):
    st, key = store
    _put(st, key, SimpleNamespace(_was_parked=False, session=object(), _registered_tool_names=["other"]))
    assert "no longer exists" in _verdict()


def test_no_live_server_points_at_mcp_list(store):
    assert "hermes mcp list" in _verdict()


def test_a_name_that_was_never_an_mcp_tool_stays_unknown():
    assert json.loads(registry.dispatch("never_registered_tool_xyz", {}))["error"] == \
        "Unknown tool: never_registered_tool_xyz"


def test_another_scopes_tool_is_not_described(monkeypatch, store):
    monkeypatch.setattr("tools.mcp.models._mcp_registry_scope", lambda: "profile-b")
    assert handlers._describe_unknown_mcp_tool(TOOL) is None
