from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import httpx
import pytest

from deepseek_remote.core.local_relay import (
    RelayConfig,
    RelayState,
    create_relay_app,
)

MODEL = "deepseek-v4-uncensored"
SECRET = "remote-super-secret-key"


def state_with(config: RelayConfig | None = None) -> RelayState:
    return RelayState(
        config
        or RelayConfig(
            upstream_url="https://tunnel.example",
            api_key=SECRET,
            model=MODEL,
        )
    )


def sse_body(chunks: list[dict[str, Any] | str]) -> bytes:
    parts: list[str] = []
    for chunk in chunks:
        if chunk == "[DONE]":
            parts.append("data: [DONE]\n\n")
        else:
            parts.append("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n")
    return "".join(parts).encode("utf-8")


def aggregate_chunks() -> list[dict[str, Any] | str]:
    return [
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "reasoning_content": "Denke "},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"reasoning_content": "nach."},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Hallo "},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "Welt"},
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city":',
                                },
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "arguments": '"Berlin","temperature":0}'
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
        {
            "id": "chatcmpl-abc",
            "object": "chat.completion.chunk",
            "created": 1700000000,
            "model": "backend-model",
            "choices": [],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
            },
        },
        "[DONE]",
    ]


async def request_app(
    app: Any,
    method: str,
    path: str,
    *,
    json_body: Any | None = None,
    headers: dict[str, str] | None = None,
    stream: bool = False,
) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:11435"
    ) as client:
        request = client.build_request(
            method,
            path,
            json=json_body,
            headers=headers or {"Authorization": "Bearer local"},
        )
        response = await client.send(request, stream=stream)
        if not stream:
            await response.aread()
        return response


async def test_non_streaming_aggregation_rewrites_model_and_forwards_tools() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        captured["auth"] = request.headers.get("authorization")
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_body(aggregate_chunks()),
        )

    body = {
        "model": "local-name",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "Wetter in Berlin?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": "Sonnig"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object"},
                },
            }
        ],
        "stream": False,
        "temperature": 0,
    }
    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(app, "POST", "/v1/chat/completions", json_body=body)
    assert response.status_code == 200
    assert captured["path"] == "/v1/chat/completions"
    assert captured["auth"] == f"Bearer {SECRET}"
    upstream_body = captured["body"]
    assert upstream_body["model"] == MODEL
    assert upstream_body["stream"] is True
    assert upstream_body["stream_options"] == {"include_usage": True}
    assert upstream_body["tools"] == body["tools"]
    assert upstream_body["messages"] == body["messages"]
    result = response.json()
    assert result["object"] == "chat.completion"
    assert result["id"] == "chatcmpl-abc"
    assert result["created"] == 1700000000
    assert result["model"] == MODEL
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["role"] == "assistant"
    assert message["content"] == "Hallo Welt"
    assert message["reasoning_content"] == "Denke nach."
    assert message["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Berlin","temperature":0}',
            },
        }
    ]
    assert result["usage"] == {
        "prompt_tokens": 10,
        "completion_tokens": 20,
        "total_tokens": 30,
    }


async def test_streaming_passthrough_keeps_sse_and_rewrites_model() -> None:
    captured: dict[str, Any] = {}
    chunks = aggregate_chunks()[:3] + ["[DONE]"]
    expected = sse_body(chunks)

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=StaticAsyncStream([expected]),
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    body = {
        "model": "local-name",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [{"type": "function", "function": {"name": "x"}}],
        "stream": True,
    }
    response = await request_app(app, "POST", "/v1/chat/completions", json_body=body)
    assert response.status_code == 200
    assert response.content == expected
    assert "text/event-stream" in response.headers["content-type"]
    assert response.headers.get("cache-control") == "no-cache"
    assert response.headers.get("x-accel-buffering") == "no"
    assert captured["auth"] == f"Bearer {SECRET}"
    assert captured["body"]["model"] == MODEL
    assert captured["body"]["stream"] is True
    assert captured["body"]["tools"] == body["tools"]
    assert "stream_options" not in captured["body"]


async def test_generic_models_route_forwards_auth_and_response() -> None:
    captured: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("authorization")
        captured["path"] = request.url.path
        captured["query"] = request.url.query
        payload = json.dumps({"object": "list", "data": [{"id": MODEL}]}).encode()
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=StaticAsyncStream([payload]),
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(app, "GET", "/v1/models?limit=1")
    assert response.status_code == 200
    assert captured == {
        "auth": f"Bearer {SECRET}",
        "path": "/v1/models",
        "query": b"limit=1",
    }
    assert response.json()["data"][0]["id"] == MODEL


async def test_connection_error_is_mapped_without_retry() -> None:
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("tunnel down", request=request)

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert calls == 1
    assert response.status_code == 502
    payload = response.json()
    assert payload["error"]["code"] == "backend_unavailable"
    assert payload["error"]["type"] == "api_error"
    assert payload["error"]["param"] is None
    assert payload["error"]["message"]


async def test_timeout_is_mapped_to_504() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "backend_timeout"


@pytest.mark.parametrize(
    ("upstream_status", "expected_status", "expected_code"),
    [
        (502, 502, "tunnel_bad_gateway"),
        (503, 503, "tunnel_unavailable"),
        (504, 504, "tunnel_timeout"),
        (524, 504, "tunnel_timeout"),
    ],
)
async def test_html_tunnel_errors_become_openai_errors(
    upstream_status: int, expected_status: int, expected_code: str
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            upstream_status,
            headers={"content-type": "text/html"},
            content=b"<!doctype html><html><body>Cloudflare error</body></html>",
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == expected_status
    payload = response.json()
    assert payload["error"]["code"] == expected_code
    assert set(payload["error"]) == {"message", "type", "param", "code"}


async def test_streaming_html_error_is_also_mapped() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            524,
            headers={"content-type": "text/html"},
            content=b"<html>timeout</html>",
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "tunnel_timeout"


async def test_upstream_json_error_is_passed_through() -> None:
    error_body = {"error": {"message": "rate limited", "type": "rate_limit_error", "code": "429"}}

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=error_body)

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 429
    assert response.json() == error_body


async def test_other_paths_and_methods_are_rejected() -> None:
    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    response = await request_app(app, "GET", "/api/other")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"
    response = await request_app(app, "DELETE", "/v1/models")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


async def test_missing_backend_configuration_returns_503() -> None:
    app = create_relay_app(RelayState(None), http_transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    response = await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "no_backend"


async def test_secret_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    await request_app(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert SECRET not in caplog.text


class StaticAsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class GatedAsyncStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], gate: asyncio.Event) -> None:
        self._chunks = chunks
        self._gate = gate
        self.closed = False

    async def __aiter__(self):
        for index, chunk in enumerate(self._chunks):
            if index == 1:
                await self._gate.wait()
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


def asgi_scope(body: bytes) -> dict[str, Any]:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"host", b"127.0.0.1:11435"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 54321),
        "server": ("127.0.0.1", 11435),
    }


async def test_sse_stream_is_forwarded_chunk_by_chunk() -> None:
    gate = asyncio.Event()
    first_chunk = b'data: {"id":"a","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
    second_chunk = b'data: {"id":"a","choices":[{"index":0,"delta":{"content":"b"}}]}\n\n'
    done_chunk = b"data: [DONE]\n\n"
    upstream_stream = GatedAsyncStream([first_chunk, second_chunk, done_chunk], gate)

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=upstream_stream,
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    body = json.dumps(
        {
            "model": "local",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
    ).encode()
    messages = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop(0)
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    chunks: list[bytes] = []
    first_sent = asyncio.Event()

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
                first_sent.set()

    task = asyncio.create_task(app(asgi_scope(body), receive, send))
    await asyncio.wait_for(first_sent.wait(), timeout=1.0)
    assert chunks == [first_chunk]
    gate.set()
    await asyncio.wait_for(task, timeout=1.0)
    assert b"".join(chunks) == first_chunk + second_chunk + done_chunk
    assert upstream_stream.closed is True


async def test_client_disconnect_closes_upstream_stream() -> None:
    gate = asyncio.Event()
    upstream_stream = GatedAsyncStream(
        [b'data: {"id":"a","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n', b"never\n\n"],
        gate,
    )

    async def handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=upstream_stream,
        )

    app = create_relay_app(state_with(), http_transport=httpx.MockTransport(handler))
    body = json.dumps(
        {
            "model": "local",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        }
    ).encode()
    messages = [{"type": "http.request", "body": body, "more_body": False}]
    disconnect = asyncio.Event()

    async def receive() -> dict[str, Any]:
        if messages:
            return messages.pop(0)
        await disconnect.wait()
        return {"type": "http.disconnect"}

    first_sent = asyncio.Event()

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.body" and message.get("body"):
            first_sent.set()

    task = asyncio.create_task(app(asgi_scope(body), receive, send))
    await asyncio.wait_for(first_sent.wait(), timeout=1.0)
    disconnect.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert upstream_stream.closed is True
