"""Iris fork (PATCHES.md T6e, Codex r1 P2a): MCP recovery waits share one ~15 s budget per turn.
Two failing calls in one turn must not each wait 10 s (OAuth) + 15 s (reconnect)."""
import pytest

from approval import context as approval_context
from tools.mcp import handlers, recovery_budget


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now


@pytest.fixture
def turn(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(recovery_budget.time, "monotonic", clock.monotonic)
    recovery_budget._reset_recovery_budget_for_tests()
    token = approval_context._approval_turn_id.set("turn-1")
    yield clock
    approval_context._approval_turn_id.reset(token)
    recovery_budget._reset_recovery_budget_for_tests()


def _waiting_reconnect(clock, granted, ready=False):
    def wait(server_name, srv, *, op_description, timeout):
        granted.append(timeout)
        clock.now += timeout  # the wait runs out its whole grant
        return ready
    return wait


def test_two_reconnect_waits_in_one_turn_share_the_budget(turn, monkeypatch):
    granted, signalled = [], []
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", _waiting_reconnect(turn, granted))
    monkeypatch.setattr(handlers._loop, "_signal_reconnect", lambda srv: signalled.append(srv) or True)
    assert handlers._budgeted_reconnect_wait("jira", "SRV", op_description="a", timeout=15) is False
    assert handlers._budgeted_reconnect_wait("jira", "SRV", op_description="b", timeout=15) is False
    assert granted == [15.0], "the second call got no wait of its own"
    assert signalled == ["SRV"], "the reconnect is still requested in the background"


def test_oauth_wait_plus_reconnect_never_exceed_the_turn_budget(turn, monkeypatch):
    granted = []

    def handle_401_on_loop(fn, timeout):
        granted.append(("oauth", timeout))
        turn.now += timeout
        return True
    monkeypatch.setattr(handlers, "_is_auth_error", lambda exc: True)
    monkeypatch.setattr(handlers._loop, "_run_on_mcp_loop", handle_401_on_loop)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda name, require_loop=False: "SRV")
    def reconnect(*a, timeout, **k):
        granted.append(("reconnect", timeout))
        turn.now += timeout  # never ready: the whole grant is spent waiting
        return False
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", reconnect)
    monkeypatch.setattr(handlers._loop, "_signal_reconnect", lambda srv: True)
    monkeypatch.setattr(handlers, "_retry_once", lambda *a, **k: "RESULT")
    monkeypatch.setattr(handlers._models, "_reset_server_error", lambda name: None)
    assert handlers._handle_auth_error_and_retry("jira", RuntimeError("401"), lambda: None, "call") == "RESULT"
    second = handlers._handle_auth_error_and_retry("jira", RuntimeError("401"), lambda: None, "call2")
    assert "reconnecting" in second, "the second call returns at once instead of waiting 10 + 15 s"
    total = sum(t for _k, t in granted)
    assert granted[:2] == [("oauth", 10.0), ("reconnect", 5.0)]
    assert total <= recovery_budget._TURN_RECOVERY_BUDGET_SEC


def test_a_spent_budget_on_a_401_is_a_back_off_answer_not_needs_reauth(turn, monkeypatch):
    recovery_budget._charge_recovery_budget(recovery_budget._TURN_RECOVERY_BUDGET_SEC)
    monkeypatch.setattr(handlers, "_is_auth_error", lambda exc: True)
    monkeypatch.setattr(handlers._loop, "_run_on_mcp_loop",
                        lambda *a, **k: pytest.fail("no OAuth wait once the budget is spent"))
    out = handlers._handle_auth_error_and_retry("jira", RuntimeError("401"), lambda: None, "call")
    assert "reconnecting" in out and "needs_reauth" not in out


def test_outside_a_turn_each_wait_is_only_capped(monkeypatch):
    recovery_budget._reset_recovery_budget_for_tests()
    granted = []
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait",
                        lambda *a, timeout, **k: granted.append(timeout) or True)
    assert handlers._budgeted_reconnect_wait("jira", "SRV", op_description="x", timeout=15)
    assert handlers._budgeted_reconnect_wait("jira", "SRV", op_description="y", timeout=15)
    assert granted == [15.0, 15.0]
