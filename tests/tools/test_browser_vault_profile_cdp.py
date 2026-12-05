"""Iris fork: the vault attaches its supervisor to the profile's ``browser.cdp_url`` when the task has
no browser_exec session (bot profiles disable browser_exec and browse with browser_cdp)."""
from unittest.mock import patch


def test_no_session_attaches_to_the_profiles_cdp_endpoint():
    from tools import browser_vault_tool

    started = {}

    class _Registry:
        def get(self, task_id):
            return None

        def get_or_start(self, *, task_id, cdp_url, dialog_policy, dialog_timeout_s):
            started.update(task_id=task_id, cdp_url=cdp_url)
            return "SUP"

    with patch("browser.supervisor.SUPERVISOR_REGISTRY", _Registry()), \
         patch("browser.session.session_for_task", return_value={}), \
         patch("browser.session_cdp.get_cdp_override_raw", return_value="ws://127.0.0.1:9222/devtools/browser/x"), \
         patch("browser.session_cdp.resolve_cdp_override", side_effect=lambda u: u):
        assert browser_vault_tool._ensure_supervisor("t1") == "SUP"
    assert started == {"task_id": "t1", "cdp_url": "ws://127.0.0.1:9222/devtools/browser/x"}


def test_no_session_and_no_endpoint_stays_none():
    from tools import browser_vault_tool

    class _Registry:
        def get(self, task_id):
            return None

        def get_or_start(self, **kw):
            raise AssertionError("must not attach without an endpoint")

    with patch("browser.supervisor.SUPERVISOR_REGISTRY", _Registry()), \
         patch("browser.session.session_for_task", return_value={}), \
         patch("browser.session_cdp.get_cdp_override_raw", return_value=""):
        assert browser_vault_tool._ensure_supervisor("t1") is None
