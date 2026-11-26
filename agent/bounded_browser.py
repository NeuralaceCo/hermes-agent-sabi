"""Explicit text/tool proposal turns. No general agent, tool executor, recovery ladder or inherited client."""

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from openai.types.chat import ChatCompletionMessage

from hermes_constants import OPENROUTER_BASE_URL


class BrowserWorkerStopped(RuntimeError):
    """Terminal for this worker. Never retry through a different driver."""


@dataclass(frozen=True, slots=True, repr=False)
class BrowserAttempt:
    grant_id: str
    attempt_id: str
    model: str
    max_output_tokens: int
    body: bytes


Reserve = Callable[[BrowserAttempt], Awaitable[bool]]
_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,63}")
_BODY_LIMIT = 65536


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _valid_call(call, names):
    if not isinstance(call, dict) or set(call) != {"type", "id", "function"} or call["type"] != "function":
        return False
    f = call["function"]
    if not (isinstance(call["id"], str) and 0 < len(call["id"]) <= 256
            and isinstance(f, dict) and set(f) == {"name", "arguments"} and isinstance(f["name"], str)
            and f["name"] in names and isinstance(f["arguments"], str)):
        return False
    try:
        return isinstance(json.loads(f["arguments"]), dict)
    except ValueError:
        return False


def _valid_messages(messages, names):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 128:
        return False
    for m in messages:
        if not isinstance(m, dict):
            return False
        role = m.get("role")
        if role == "assistant" and "tool_calls" in m:
            calls = m["tool_calls"]
            if (set(m) - {"role", "content", "tool_calls"} or not isinstance(calls, list)
                    or len(calls) != 1 or not _valid_call(calls[0], names)
                    or (m.get("content") is not None and not isinstance(m["content"], str))):
                return False
        elif role == "tool":
            if (set(m) != {"role", "content", "tool_call_id"} or not isinstance(m["content"], str)
                    or not isinstance(m["tool_call_id"], str)):
                return False
        elif role not in ("system", "user", "assistant") or set(m) != {"role", "content"} or not isinstance(m["content"], str):
            return False
    return True


def open_worker(grant_id: str, tools: list, reserve: Reserve, max_output_tokens: int, timeout_s: float, policy):
    from tools.delegate_tool_config import _load_config, _resolve_delegation_credentials

    cfg = _load_config()
    model = cfg.get("model")
    if (cfg.get("provider") != "openrouter" or not isinstance(model, str)
            or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", model)
            or model.lower().startswith("openrouter/") or cfg.get("base_url") or cfg.get("request_overrides")
            or cfg.get("api_mode") not in (None, "", "chat_completions")):
        raise BrowserWorkerStopped("unsupported delegation route")
    if ((policy.allowed_providers is not None and not policy.allow_any_provider and "openrouter" not in policy.allowed_providers)
            or (policy.allowed_models is not None and not policy.allow_any_model and model.lower() not in policy.allowed_models)):
        raise BrowserWorkerStopped("delegation route is outside the plugin allowlist")
    try:
        route = _resolve_delegation_credentials(cfg, None)
    except Exception:
        raise BrowserWorkerStopped("delegation route unavailable") from None
    if (route["provider"] != "openrouter" or route["model"] != model or not route["api_key"]
            or (route["base_url"] or "").rstrip("/") != OPENROUTER_BASE_URL or route["request_overrides"]
            or route["api_mode"] not in (None, "chat_completions") or route.get("command")):
        raise BrowserWorkerStopped("unsupported delegation route")
    effort = cfg.get("reasoning_effort")
    if effort not in (None, "", "none", "minimal", "low", "medium", "high", "xhigh"):
        raise BrowserWorkerStopped("unsupported delegation reasoning effort")
    return BoundedBrowserWorker(grant_id, tools, reserve, max_output_tokens, timeout_s, model, route["api_key"], effort)


class BoundedBrowserWorker:
    """Single-caller async context, obtained from the plugin LLM facade."""

    def __init__(self, grant_id, tools, reserve, output, timeout, model, key, effort):
        if (not isinstance(grant_id, str) or not 1 <= len(grant_id) <= 256 or not callable(reserve)
                or type(output) is not int or not 1 <= output <= 4096
                or type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 120):
            raise ValueError("invalid browser worker limits or grant")
        if not isinstance(tools, list) or not 1 <= len(tools) <= 16:
            raise ValueError("expected a fixed list of up to 16 function tools")
        names = set()
        for tool in tools:
            f = tool.get("function") if isinstance(tool, dict) else None
            if (not isinstance(f, dict) or set(tool) != {"type", "function"} or tool["type"] != "function"
                    or set(f) - {"name", "description", "parameters", "strict"} or not isinstance(f.get("name"), str)
                    or not _NAME.fullmatch(f["name"]) or f["name"] in names
                    or not isinstance(f.get("parameters"), dict) or f["parameters"].get("type") != "object"):
                raise ValueError("invalid browser function tool")
            names.add(f["name"])
        self._tools = _encode(tools)
        if len(self._tools) > _BODY_LIMIT:
            raise ValueError("browser tool schemas too large")
        self._names = frozenset(names)
        self._grant, self._reserve, self._output = grant_id, reserve, output
        self._model, self._effort = model, effort
        self._deadline = time.monotonic() + timeout
        self._client = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
                                         trust_env=False, follow_redirects=False, timeout=timeout,
                                         headers={"Authorization": f"Bearer {key}", "Accept-Encoding": "identity"})
        self._loop = None
        self._busy = self._stopped = False

    async def __aenter__(self):
        if self._loop is not None or self._stopped:
            raise BrowserWorkerStopped("worker is not available")
        self._loop = asyncio.get_running_loop()
        return self

    async def __aexit__(self, *_):
        self._stopped = True
        await self._client.aclose()

    def _check_live(self):
        if self._stopped or time.monotonic() >= self._deadline or asyncio.current_task().cancelling():
            raise BrowserWorkerStopped("worker stopped or expired")

    async def _admit(self, attempt):
        try:
            reservation = asyncio.ensure_future(self._reserve(attempt))
        except Exception:
            raise BrowserWorkerStopped("attempt admission unavailable") from None
        try:
            admitted = await asyncio.shield(reservation)
        except asyncio.CancelledError:
            reservation.cancel()
            reservation.add_done_callback(lambda f: None if f.cancelled() else f.exception())
            raise
        except Exception:
            raise BrowserWorkerStopped("attempt admission unavailable") from None
        if admitted is not True:
            raise BrowserWorkerStopped("attempt not admitted")
        self._check_live()

    async def _send(self, req):
        response = await self._client.send(req, stream=True)
        try:
            if response.status_code != 200:
                raise BrowserWorkerStopped("provider refused the attempt")
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise BrowserWorkerStopped("unsupported provider response encoding")
            raw = bytearray()
            async for part in response.aiter_bytes():
                if len(raw) + len(part) > 256 * 1024:
                    raise BrowserWorkerStopped("provider response too large")
                raw.extend(part)
            return raw
        finally:
            await response.aclose()

    async def turn(self, messages: list) -> ChatCompletionMessage:
        if asyncio.get_running_loop() is not self._loop or self._busy:
            raise RuntimeError("worker requires a single active caller in its async context")
        self._busy = True
        try:
            self._check_live()
            if not _valid_messages(messages, self._names):
                raise BrowserWorkerStopped("invalid browser worker history")
            payload = {"model": self._model, "messages": messages, "tools": json.loads(self._tools),
                       "max_tokens": self._output, "stream": False, "parallel_tool_calls": False,
                       "provider": {"allow_fallbacks": False, "require_parameters": True}}
            if self._effort:
                payload["reasoning"] = {"effort": self._effort}
            body = _encode(payload)
            if len(body) > _BODY_LIMIT:
                raise BrowserWorkerStopped("browser worker request too large")
            async with asyncio.timeout(self._deadline - time.monotonic()):
                for n in range(2):
                    req = self._client.build_request("POST", OPENROUTER_BASE_URL + "/chat/completions",
                                                     headers={"Content-Type": "application/json"}, content=body)
                    attempt = BrowserAttempt(self._grant, uuid.uuid4().hex, self._model, self._output, req.content)
                    self._check_live()
                    await self._admit(attempt)
                    try:
                        raw = await self._send(req)
                    except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                        if n == 0:
                            continue
                        raise BrowserWorkerStopped("provider disconnected") from None
                    self._check_live()
                    choice, = json.loads(raw)["choices"]
                    msg = choice["message"]
                    if msg.get("role") != "assistant" or msg.get("function_call"):
                        raise BrowserWorkerStopped("invalid proposal")
                    calls = msg.get("tool_calls")
                    text = msg.get("content")
                    if (choice["finish_reason"] == "tool_calls" and isinstance(calls, list) and len(calls) == 1
                            and _valid_call(calls[0], self._names) and (text is None or isinstance(text, str))):
                        return ChatCompletionMessage(role="assistant", content=text, tool_calls=calls)
                    if choice["finish_reason"] == "stop" and not calls and isinstance(text, str) and text.strip():
                        return ChatCompletionMessage(role="assistant", content=text)
                    raise BrowserWorkerStopped("invalid or incomplete proposal")
        except asyncio.CancelledError:
            self._stopped = True
            raise
        except BrowserWorkerStopped:
            self._stopped = True
            raise
        except Exception:
            self._stopped = True
            raise BrowserWorkerStopped("worker admission or provider unavailable") from None
        finally:
            self._busy = False
