"""Iris fork (PATCHES.md T6f): a recovery that never parked logs one proof line where the runtime
accepts the session; BusinessOS' mcp_watchdog closes its incident on it."""
import logging

from tools.mcp.connection import MCPServerTask


def test_a_suspect_session_proven_again_logs_recovered(caplog):
    task = MCPServerTask("jira")
    task.mark_suspect("keepalive failed: TimeoutError")
    with caplog.at_level(logging.INFO, logger="tools.mcp.client"):
        task._mark_session_proven()
    lines = [r.getMessage() for r in caplog.records if r.name == "tools.mcp.client"]
    assert any(m.startswith("MCP server 'jira': recovered — session healthy again after reconnect") for m in lines)


def test_a_healthy_first_proof_logs_nothing(caplog):
    task = MCPServerTask("jira")
    with caplog.at_level(logging.INFO, logger="tools.mcp.client"):
        task._mark_session_proven()
    assert not [r for r in caplog.records if "healthy again" in r.getMessage()]


def test_a_parked_revival_keeps_upstreams_line_only(caplog):
    task = MCPServerTask("jira")
    task._was_parked = True
    task.mark_suspect("x")
    with caplog.at_level(logging.INFO, logger="tools.mcp.client"):
        task._mark_session_proven()
    lines = [r.getMessage() for r in caplog.records if "healthy again" in r.getMessage()]
    assert len(lines) == 1 and "revived" in lines[0]
