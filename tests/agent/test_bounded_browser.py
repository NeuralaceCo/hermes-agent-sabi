import asyncio
import json
import sqlite3
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from agent import bounded_browser as bb
from agent.plugin_llm import PluginLlm, PluginLlmTrustError
from tools import delegate_tool_config as config


@pytest.fixture
def setup(monkeypatch):
    from hermes_cli import config as hc

    llm = PluginLlm(plugin_id="fixture")
    trust = {"allow_bounded_browser_worker": True}
    monkeypatch.setattr(hc, "load_config_readonly", lambda: {"plugins": {"entries": {"fixture": {"llm": trust}}}})
    cfg = {"provider": "openrouter", "model": "vendor/test-model"}
    monkeypatch.setattr(config, "_load_config", lambda: cfg)
    route = {**cfg, "api_key": "fake-test-only", "base_url": bb.OPENROUTER_BASE_URL, "api_mode": "chat_completions",
             "request_overrides": {}}
    resolve = Mock(return_value=route)
    monkeypatch.setattr(config, "_resolve_delegation_credentials", resolve)
    send = AsyncMock(return_value=httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": "The fixture is open."}, "finish_reason": "stop"}]}))
    monkeypatch.setattr(bb.httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(send))
    tools = [{"type": "function", "function": {"name": "read_hours", "parameters": {"type": "object"}}}]

    def worker(reserve, **options):
        return llm.bounded_browser_worker(grant_id="test-grant", tools=tools, reserve=reserve,
                                          max_output_tokens=32, **options)
    return worker, send, trust, resolve, tools


history = [{"role": "user", "content": "Check the hours."}]


@pytest.mark.parametrize("setting", [None, False, "false", "true", 1])
def test_requires_explicit_host_opt_in(setup, setting):
    worker, send, trust, resolve, _ = setup
    trust["allow_bounded_browser_worker"] = setting
    reserve = AsyncMock()
    with pytest.raises(PluginLlmTrustError):
        worker(reserve)
    resolve.assert_not_called()
    reserve.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.parametrize("key,value", [("base_url", "https://other.example/"),
                                       ("request_overrides", {"extra_body": {"tools": []}}),
                                       ("model", "unconfigured"), ("api_mode", "anthropic_messages")])
def test_changed_resolved_route_does_not_dispatch(setup, key, value):
    worker, send, _, resolve, _ = setup
    reserve = AsyncMock()
    resolve.return_value[key] = value
    with pytest.raises(bb.BrowserWorkerStopped):
        worker(reserve)
    reserve.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.parametrize("field", ["allowed_models", "allowed_providers"])
def test_opt_in_does_not_override_existing_plugin_allowlist(setup, field):
    worker, send, trust, resolve, _ = setup
    trust[field] = ["unrelated"]
    with pytest.raises(bb.BrowserWorkerStopped, match="allowlist"):
        worker(AsyncMock())
    resolve.assert_not_called()
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [False, None, 1, "yes", TimeoutError()])
async def test_ambiguous_admission_is_terminal(setup, outcome):
    worker, send, *_ = setup
    reserve = AsyncMock(side_effect=outcome if isinstance(outcome, BaseException) else None, return_value=outcome)
    async with worker(reserve) as w:
        for _ in range(2):
            with pytest.raises(bb.BrowserWorkerStopped):
                await w.turn(history)
    reserve.assert_awaited_once()
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_expired_reservation_cannot_send_even_if_callback_returns_true_after_cancel(setup):
    worker, send, *_ = setup
    release = asyncio.Event()
    settled = asyncio.Event()
    async def late(_):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
            settled.set()
            return True
    try:
        async with worker(late, timeout_s=0.08) as w:
            with pytest.raises(bb.BrowserWorkerStopped):
                await asyncio.wait_for(w.turn(history), timeout=2)
    finally:
        release.set()
    await asyncio.wait_for(settled.wait(), 2)
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_timeout_after_send_has_no_refund_or_retry(setup):
    worker, send, *_ = setup
    reserve = AsyncMock(return_value=True)
    async def hung(_):
        await asyncio.Event().wait()
    send.side_effect = hung
    async with worker(reserve, timeout_s=0.08) as w:
        for _ in range(2):
            with pytest.raises(bb.BrowserWorkerStopped):
                await w.turn(history)
    reserve.assert_awaited_once()
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_one_in_flight_and_cancellation_latches_stop(setup):
    worker, send, *_ = setup
    started = asyncio.Event()
    async def reserve(_):
        started.set()
        await asyncio.Event().wait()
    async with worker(reserve) as w:
        in_flight = asyncio.create_task(w.turn(history))
        await asyncio.wait_for(started.wait(), 2)
        with pytest.raises(RuntimeError, match="single active caller"):
            await w.turn(history)
        in_flight.cancel()
        with pytest.raises(asyncio.CancelledError):
            await in_flight
        with pytest.raises(bb.BrowserWorkerStopped):
            await w.turn(history)
    send.assert_not_awaited()


@pytest.mark.asyncio
async def test_concurrent_and_reopened_workers_share_caller_owned_durable_grant(tmp_path, setup):
    worker, send, *_ = setup
    path = tmp_path / "ledger.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("create table grant_budget(grant_id text primary key, remaining integer not null)")
        db.execute("insert into grant_budget values('test-grant', 1)")
    ids = []
    def reserve_in_db(grant):
        with sqlite3.connect(path) as db:
            return db.execute("update grant_budget set remaining=remaining-1 where grant_id=? and remaining>0",
                              (grant,)).rowcount == 1
    async def reserve(a):
        ids.append(a.attempt_id)
        return await asyncio.to_thread(reserve_in_db, a.grant_id)
    async def run():
        async with worker(reserve) as w:
            return await w.turn(history)
    results = await asyncio.gather(run(), run(), return_exceptions=True)
    assert sum(isinstance(r, bb.BrowserWorkerStopped) for r in results) == 1
    with pytest.raises(bb.BrowserWorkerStopped):
        await run()
    assert len(set(ids)) == 3
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_growth_in_replayed_input_is_reserved_before_the_second_send(setup):
    worker, send, *_ = setup
    remaining = 1800
    charges = []
    async def reserve(attempt):
        nonlocal remaining
        fixture_charge = len(attempt.body) + 32 + attempt.max_output_tokens
        charges.append(fixture_charge)
        if fixture_charge > remaining:
            return False
        remaining -= fixture_charge
        return True
    async with worker(reserve) as w:
        first = await w.turn(history)
        second_history = history + [first.model_dump(exclude_none=True), {"role": "user", "content": "a" * 1400}]
        with pytest.raises(bb.BrowserWorkerStopped, match="not admitted"):
            await w.turn(second_history)
    assert len(charges) == 2
    assert 0 < remaining < charges[1]
    send.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("messages", [[{"role": "user", "content": [{"image_url": "https://site.example/file"}]}],
                                      [{"role": "user", "content": "x" * 65536}],
                                      [{"role": "user", "content": "x", "tools": []}]])
async def test_invalid_or_oversized_history_stops_before_reservation(setup, messages):
    worker, send, *_ = setup
    reserve = AsyncMock(return_value=True)
    async with worker(reserve) as w:
        with pytest.raises(bb.BrowserWorkerStopped):
            await w.turn(messages)
    reserve.assert_not_awaited()
    send.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [httpx.Response(307, headers={"Location": "https://elsewhere.example"}),
                                      httpx.Response(500), httpx.Response(200, content=b"bad"),
                                      httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls",
                                          "message": {"role": "assistant", "tool_calls": [{"id": "1", "type": "function",
                                              "function": {"name": "unlisted", "arguments": "{}"}}]}}]})])
async def test_no_redirect_summary_fallback_or_result_repair(setup, response):
    worker, send, _, _, tools = setup
    send.return_value = response
    reserve = AsyncMock(return_value=True)
    async with worker(reserve) as w:
        tools[0]["function"]["name"] = "unlisted"
        with pytest.raises(bb.BrowserWorkerStopped):
            await w.turn(history)
        with pytest.raises(bb.BrowserWorkerStopped):
            await w.turn(history)
    reserve.assert_awaited_once()
    send.assert_awaited_once()
    attempted = reserve.await_args.args[0]
    assert attempted.body == send.await_args.args[0].content
    assert b"fake-test-only" not in attempted.body
    assert json.loads(attempted.body)["tools"][0]["function"]["name"] == "read_hours"
