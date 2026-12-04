"""cap-ts sign-in links: a task's embedder names the hosts its sign-in links may carry their token on."""

import json
from unittest.mock import patch

import pytest

import tools.browser_tool as bt


@pytest.fixture(autouse=True)
def _cloud_backend(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)
    bt._sign_in_link_hosts.clear()
    with patch("tools.browser_tool_cloud._is_local_backend", return_value=False), \
         patch("tools.browser_tool._is_safe_url", return_value=True), \
         patch("tools.browser_tool.check_website_access", return_value=None):
        yield
    bt._sign_in_link_hosts.clear()


LINK = "https://shop.example/account/magic?token=7730929c7ce703dc1f386e5d"


def refused(url, task_id="t1"):
    err = bt._url_policy_error(url, task_id=task_id)
    return err is not None and "credential-like query parameter" in err["error"]


def test_no_hosts_named_refuses_as_before():
    assert refused(LINK)
    assert refused(LINK, task_id=None)


def test_named_host_passes_sign_in_names():
    bt.set_sign_in_link_hosts("t1", ["shop.example", "id.shop.example"])
    assert not refused(LINK)
    assert not refused("https://id.shop.example/cb?token=abc&code=xyz&next=%2Fhome")
    assert not refused("https://SHOP.example./account/magic?token=abc")


def test_other_hosts_tasks_and_forms_stay_refused():
    bt.set_sign_in_link_hosts("t1", ["shop.example"])
    assert refused("https://evil.example/account/magic?token=abc")
    assert refused("https://sub.shop.example/account/magic?token=abc")
    assert refused(LINK, task_id="t2")
    assert refused(LINK, task_id=None)
    assert refused("http://shop.example/account/magic?token=abc")
    assert refused("https://shop.example:8443/account/magic?token=abc")


@pytest.mark.parametrize("name", ["access_token", "api_key", "client_secret", "signature", "x-amz-signature", "jwt",
                                  "password", "secret", "session_id", "auth_token"])
def test_key_style_names_stay_refused_on_a_named_host(name):
    bt.set_sign_in_link_hosts("t1", ["shop.example"])
    assert refused(f"https://shop.example/cb?{name}=abc")
    assert refused(f"https://shop.example/cb?token=abc&{name}=def")


def test_api_key_prefix_stays_refused_on_a_named_host():
    bt.set_sign_in_link_hosts("t1", ["shop.example"])
    err = bt._secret_url_error("https://shop.example/account/magic?token=" + "sk-" + "a" * 30)
    assert err is not None and "API key" in err["error"]


def test_clearing_restores_the_refusal():
    bt.set_sign_in_link_hosts("t1", ["shop.example"])
    bt.set_sign_in_link_hosts("t1", [])
    assert refused(LINK)


def test_browser_navigate_reads_the_task_hosts():
    bt.set_sign_in_link_hosts("t1", ["shop.example"])
    ok = {"success": True, "data": {"title": "Signed in", "url": "https://shop.example/account"}}
    with patch("tools.browser_tool._navigation_session_key", return_value="t1"), \
         patch("tools.browser_tool_session._get_session_info", return_value={"_first_nav": False}), \
         patch("tools.browser_tool_session._run_navigate", return_value=ok), \
         patch("tools.browser_tool._attach_auto_snapshot"):
        assert json.loads(bt.browser_navigate(LINK, task_id="t1"))["success"] is True
        blocked = json.loads(bt.browser_navigate(LINK, task_id="t2"))
    assert blocked["success"] is False and "credential-like" in blocked["error"]
