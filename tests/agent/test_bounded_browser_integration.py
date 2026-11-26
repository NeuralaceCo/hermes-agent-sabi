"""Exercise the opt-in worker and ordinary plugin completion at their HTTP boundaries."""

import json
import os
import socket
from pathlib import Path

import httpx
import pytest
from openai.types.chat import ChatCompletionMessage

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest


MODEL = "anthropic/claude-haiku-4.5"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "browser_snapshot",
        "description": "Propose reading the current page",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}]
MESSAGES = [{"role": "user", "content": "Read the current page."}]


@pytest.fixture
def llm(monkeypatch):
    def no_network(*args, **kwargs):
        pytest.fail("provider request escaped the mock transport")

    monkeypatch.setattr(socket, "getaddrinfo", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    plugin = "browser-integration"
    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(json.dumps({
        "plugins": {"entries": {plugin: {"llm": {
            "allow_bounded_browser_worker": True,
            "allowed_providers": ["openrouter"],
            "allowed_models": [MODEL],
            "allow_provider_override": True,
            "allow_model_override": True,
        }}}},
        "delegation": {"provider": "openrouter", "model": MODEL},
    }))
    return PluginContext(PluginManifest(name=plugin, key=plugin, source="test"), PluginManager()).llm


def completion(call_id=None):
    message = {"role": "assistant", "content": None if call_id else "ordinary result"}
    if call_id:
        message["tool_calls"] = [{
            "id": call_id, "type": "function",
            "function": {"name": "browser_snapshot", "arguments": "{}"},
        }]
    return httpx.Response(200, json={
        "id": "completion", "object": "chat.completion", "created": 1, "model": MODEL,
        "choices": [{"index": 0, "finish_reason": "tool_calls" if call_id else "stop", "message": message}],
    })


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [1, 2])
async def test_disconnect_requires_fresh_admission_only_on_bounded_route(llm, monkeypatch, available):
    from agent import auxiliary_client, bounded_browser

    attempts, bounded_sends, ordinary_sends = [], [], []

    async def reserve(attempt):
        attempts.append(attempt)
        return len(attempts) <= available

    def bounded_http(request):
        assert str(request.url) == ENDPOINT
        bounded_sends.append(request.content)
        assert len(bounded_sends) == len(attempts)
        assert request.content == attempts[-1].body
        if len(bounded_sends) == 1:
            raise httpx.RemoteProtocolError("peer closed connection", request=request)
        return completion("retry-result")

    def ordinary_http(request):
        assert str(request.url) == ENDPOINT
        ordinary_sends.append(request.content)
        if len(ordinary_sends) == 1:
            raise httpx.RemoteProtocolError("peer closed connection", request=request)
        return completion()

    monkeypatch.setattr(bounded_browser.httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(bounded_http))
    async with llm.bounded_browser_worker(
        grant_id="grant-disconnect", tools=TOOLS, reserve=reserve, max_output_tokens=256,
    ) as worker:
        if available == 1:
            with pytest.raises(bounded_browser.BrowserWorkerStopped):
                await worker.turn(MESSAGES)
        else:
            assert (await worker.turn(MESSAGES)).tool_calls[0].id == "retry-result"

    assert len(bounded_sends) == available
    assert len(attempts) == len({a.attempt_id for a in attempts}) == 2
    assert attempts[0].body == attempts[1].body
    assert all(a.grant_id == "grant-disconnect" and a.model == MODEL and a.max_output_tokens == 256 for a in attempts)
    monkeypatch.setattr(auxiliary_client, "_TRANSIENT_RETRY_BACKOFF_BASE", 0)
    monkeypatch.setattr(auxiliary_client, "_transient_retry_count", lambda: 1)
    monkeypatch.setattr(auxiliary_client, "_client_cache", {})
    with httpx.Client(transport=httpx.MockTransport(ordinary_http)) as ordinary:
        monkeypatch.setattr(auxiliary_client, "_openai_http_client_kwargs", lambda *_: {"http_client": ordinary})
        result = llm.complete(MESSAGES, provider="openrouter", model=MODEL)
    assert result.text == "ordinary result"
    assert len(ordinary_sends) == 2
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_two_turns_admit_the_actual_observation_and_stop_before_an_unfunded_send(llm, monkeypatch):
    from agent import bounded_browser

    attempts, sends = [], []

    async def reserve(attempt):
        attempts.append(attempt)
        return len(attempts) <= 2

    def respond(request):
        assert str(request.url) == ENDPOINT
        assert isinstance(attempts[-1].body, bytes)
        assert attempts[-1].body == request.content
        sends.append(json.loads(request.content))
        return completion(f"call-{len(sends)}")

    monkeypatch.setattr(bounded_browser.httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond))
    async with llm.bounded_browser_worker(
        grant_id="grant-two-turns", tools=TOOLS, reserve=reserve, max_output_tokens=256,
    ) as worker:
        first = await worker.turn(MESSAGES)
        assert isinstance(first, ChatCompletionMessage)
        assert len(first.tool_calls) == 1
        assert first.tool_calls[0].function.name == "browser_snapshot"
        observed = [*MESSAGES, first.model_dump(exclude_none=True),
                    {"role": "tool", "tool_call_id": first.tool_calls[0].id, "content": "Page now says: shipped."}]
        second = await worker.turn(observed)
        assert second.tool_calls[0].id == "call-2"
        with pytest.raises(bounded_browser.BrowserWorkerStopped):
            await worker.turn(observed)

    assert [send["messages"] for send in sends] == [MESSAGES, observed]
    assert all(send["tools"] == TOOLS and send["model"] == MODEL and send["max_tokens"] == 256 for send in sends)
    assert len(attempts) == len({a.attempt_id for a in attempts}) == 3
    assert all(a.grant_id == "grant-two-turns" for a in attempts)
