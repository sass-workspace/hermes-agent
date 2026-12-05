"""Iris fork: without a browser_exec session the vault works on the ONE tab browser_cdp last drove in the
task (else the only web page), pinned for the whole action; ambiguous or missing tabs are refused
(Codex 2026-12-05: a two-tab probe filled the stale same-origin tab)."""
import json
from contextlib import ExitStack
from unittest.mock import patch

import pytest

ENDPOINT = "ws://127.0.0.1:9222/devtools/browser/x"
TABS = [{"targetId": "A", "type": "page", "url": "https://login.test/old"},
        {"targetId": "B", "type": "page", "url": "https://login.test/signin"}]


class _Sup:
    def __init__(self):
        self.driven, self.focused = None, []

    def set_driven_target(self, target_id):
        self.driven = target_id

    def focus_page(self, origin, *, accept=None, timeout=10.0):
        # upstream: the driven tab is the only candidate when it is on the origin
        self.focused.append((origin, self.driven, accept))
        return {"ok": True, "url": "https://login.test/signin", "session_id": f"S-{self.driven}"}

    def current_page_session(self):
        return f"S-{self.driven}"


class _Registry:
    def __init__(self):
        self.sup, self.starts = _Sup(), 0

    def get(self, task_id):
        return None

    def get_or_start(self, *, task_id, cdp_url, dialog_policy, dialog_timeout_s):
        assert cdp_url == ENDPOINT
        self.starts += 1
        return self.sup


@pytest.fixture
def browser(monkeypatch):
    from tools import browser_cdp_tool

    browser_cdp_tool._LAST_TARGETS.clear()
    registry, tabs = _Registry(), list(TABS)

    async def fake_cdp_call(ws_url, method, params, target_id, timeout, **_kw):
        assert method == "Target.getTargets"
        return {"targetInfos": tabs}

    with ExitStack() as stack:
        stack.enter_context(patch("browser.supervisor.SUPERVISOR_REGISTRY", registry))
        stack.enter_context(patch("browser.session.session_for_task", return_value={}))
        stack.enter_context(patch("browser.session_cdp.get_cdp_override_raw", return_value=ENDPOINT))
        stack.enter_context(patch.object(browser_cdp_tool, "_resolve_cdp_endpoint", return_value=ENDPOINT))
        stack.enter_context(patch.object(browser_cdp_tool, "_cdp_call", fake_cdp_call))
        yield registry, tabs
    browser_cdp_tool._LAST_TARGETS.clear()


def _drive(task_id, target):
    from tools import browser_cdp_tool
    browser_cdp_tool._note_used_target(task_id, ENDPOINT, "Runtime.evaluate", {}, target, {})


def test_the_tab_browser_cdp_drove_is_pinned_not_the_first_same_origin_tab(browser):
    from tools import browser_vault_tool as v
    registry, _tabs = browser
    _drive("t1", "B")
    sup = v._ensure_supervisor("t1")
    assert isinstance(sup, v._PinnedTabSupervisor) and sup.target_id == "B"
    assert sup.focus_page("https://login.test", accept="probe")["ok"]
    assert registry.sup.focused[-1] == ("https://login.test", "B", None)  # never a probe over other tabs


def test_the_pinned_tab_on_another_site_is_refused(browser):
    from tools import browser_vault_tool as v
    _registry, tabs = browser
    _drive("t1", "B")
    sup = v._ensure_supervisor("t1")
    tabs[1] = {"targetId": "B", "type": "page", "url": "https://evil.test/"}
    assert not sup.focus_page("https://login.test")["ok"]


def test_two_tabs_and_none_driven_are_refused_inside_an_action(browser):
    from tools import browser_vault_tool as v

    @v._pin_cdp_tab
    def action():
        assert v._ensure_supervisor("t2") is None
        return v._unreadable_page_refusal("t2", "no page")
    out = action()
    assert out["error_type"] == "tab_ambiguous" and "2 tabs" in out["error"]


def test_a_recorded_tab_that_closed_is_refused_never_replaced(browser):
    from tools import browser_vault_tool as v
    _drive("t3", "GONE")

    @v._pin_cdp_tab
    def action():
        assert v._ensure_supervisor("t3") is None
        return v._unreadable_page_refusal("t3", "no page")
    assert action()["error_type"] == "tab_ambiguous"


def test_one_web_page_and_no_record_uses_that_page(browser):
    from tools import browser_vault_tool as v
    _registry, tabs = browser
    del tabs[0]
    assert v._ensure_supervisor("t4").target_id == "B"


def test_the_tab_is_picked_once_per_action(browser):
    from tools import browser_vault_tool as v
    registry, _tabs = browser
    _drive("t5", "B")

    @v._pin_cdp_tab
    def action():
        first = v._ensure_supervisor("t5")
        _drive("t5", "A")  # a later browser_cdp call inside the action does not move the fill
        return first, v._ensure_supervisor("t5")
    first, second = action()
    assert first is second and second.target_id == "B" and registry.starts == 1


def test_browser_cdp_records_created_and_activated_tabs():
    from tools import browser_cdp_tool
    browser_cdp_tool._LAST_TARGETS.clear()
    browser_cdp_tool._note_used_target("t6", ENDPOINT, "Target.createTarget", {}, None, {"targetId": "N"})
    assert browser_cdp_tool.last_used_record("t6") == (ENDPOINT, "N")
    browser_cdp_tool._note_used_target("t6", ENDPOINT, "Target.activateTarget", {"targetId": "M"}, None, {})
    assert browser_cdp_tool.last_used_record("t6") == (ENDPOINT, "M")
    browser_cdp_tool._LAST_TARGETS.clear()


def test_no_endpoint_stays_none():
    from tools import browser_vault_tool as v
    with patch("browser.supervisor.SUPERVISOR_REGISTRY", _Registry()), \
         patch("browser.session.session_for_task", return_value={}), \
         patch("browser.session_cdp.get_cdp_override_raw", return_value=""):
        assert v._ensure_supervisor("t7") is None
