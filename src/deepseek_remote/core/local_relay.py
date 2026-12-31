"""Loopback-only OpenAI-compatible relay.

The relay accepts ``GET``/``POST`` requests below ``/v1/`` from local coding
agents, replaces the local ``Authorization`` header with the remote bearer
token, and forwards the request to the tunnel origin.

Chat completion requests are always sent upstream as streams.  Streaming
clients receive the SSE chunks as they arrive.  Non-streaming clients get a
complete ``chat.completion`` object assembled from the SSE deltas so that long
generations keep producing traffic and do not run into tunnel timeouts.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from deepseek_remote.core.connection_code import MODEL_ALIAS

logger = logging.getLogger("deepseek_remote.relay")

RELAY_HOST = "127.0.0.1"
DEFAULT_RELAY_PORT = 11435
DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
_SKIP_REQUEST_HEADERS = frozenset(
    {"host", "authorization", "content-length", "accept-encoding"}
)
_SKIP_RESPONSE_HEADERS = frozenset(
    {
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "server",
        "date",
    }
)
_HOP_BY_HOP_HEADERS = _HOP_BY_HOP_HEADERS | {"proxy-connection"}


class MissingBackendError(RuntimeError):
    """Raised when the relay has no active backend configuration."""


class ClientDisconnectedError(RuntimeError):
    """Raised when the local client disconnected during aggregation."""


class UpstreamStreamError(RuntimeError):
    """Raised when an upstream SSE stream contains an error payload."""


@dataclass(frozen=True)
class RelayConfig:
    upstream_url: str
    api_key: str = field(repr=False)
    model: str = MODEL_ALIAS


class RelayState:
    """Thread-safe holder for the active relay configuration."""

    def __init__(self, config: RelayConfig | None = None) -> None:
        self._lock = threading.Lock()
        self._config = config

    def snapshot(self) -> RelayConfig | None:
        with self._lock:
            return self._config

    def update(self, config: RelayConfig | None) -> None:
        with self._lock:
            self._config = config


def find_free_port(preferred: int = DEFAULT_RELAY_PORT, host: str = RELAY_HOST) -> int:
    """Return the preferred port or the next free port on the loopback host."""
    for port in range(preferred, min(preferred + 100, 65536)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError("Kein freier lokaler Port für das Relay gefunden.")


def _json_error(
    status_code: int,
    message: str,
    *,
    code: str,
    error_type: str = "api_error",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": code,
            }
        },
    )


def _map_tunnel_status(status_code: int) -> int:
    if status_code == 502:
        return 502
    if status_code == 503:
        return 503
    if status_code in (504, 524):
        return 504
    if status_code >= 500:
        return 502
    return status_code


def _html_error_response(status_code: int) -> JSONResponse:
    mapped = _map_tunnel_status(status_code)
    if mapped == 502:
        code = "tunnel_bad_gateway"
    elif mapped == 503:
        code = "tunnel_unavailable"
    else:
        code = "tunnel_timeout"
    return _json_error(
        mapped,
        "Der Tunnel meldet einen Fehler. Die Sitzung ist beendet oder der Verbindungscode ist veraltet.",
        code=code,
        error_type="api_error",
    )


def _exception_response(exc: Exception) -> JSONResponse:
    if isinstance(exc, httpx.ConnectError):
        return _json_error(
            502,
            "Backend nicht erreichbar. Die Sitzung ist beendet oder der Verbindungscode ist veraltet.",
            code="backend_unavailable",
        )
    if isinstance(exc, httpx.TimeoutException):
        return _json_error(
            504,
            "Zeitüberschreitung beim Backend. Bitte erneut versuchen.",
            code="backend_timeout",
        )
    if isinstance(exc, httpx.HTTPError):
        return _json_error(
            502,
            "Backend nicht erreichbar. Die Sitzung ist beendet oder der Verbindungscode ist veraltet.",
            code="backend_unavailable",
        )
    return _json_error(502, "Unerwarteter Fehler beim Backend-Zugriff.", code="backend_error")


async def _map_upstream_error(
    status_code: int, headers: httpx.Headers, content: bytes
) -> Response:
    content_type = headers.get("content-type", "").lower()
    is_html = "text/html" in content_type or content.lstrip().startswith(b"<")
    if is_html:
        return _html_error_response(status_code)
    media_type = content_type.split(";", 1)[0].strip() or "application/json"
    return Response(content=content, status_code=status_code, media_type=media_type)


def _build_upstream_headers(request: Request, config: RelayConfig) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name, value in request.headers.items():
        lower = name.lower()
        if lower in _HOP_BY_HOP_HEADERS or lower in _SKIP_REQUEST_HEADERS:
            continue
        headers[name] = value
    headers["Authorization"] = f"Bearer {config.api_key}"
    headers["Accept-Encoding"] = "identity"
    return headers


def _response_headers(upstream: httpx.Response) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name, value in upstream.headers.items():
        lower = name.lower()
        if lower in _SKIP_RESPONSE_HEADERS or lower in _HOP_BY_HOP_HEADERS:
            continue
        headers[name] = value
    return headers


def _upstream_target(base_url: str, request: Request) -> str:
    url = base_url.rstrip("/") + request.url.path
    if request.url.query:
        url += "?" + request.url.query
    return url


def _make_client(transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=DEFAULT_TIMEOUT,
        transport=transport,
        follow_redirects=False,
    )


def _apply_model_and_stream(payload: dict[str, Any], config: RelayConfig) -> tuple[bool, bytes]:
    payload = dict(payload)
    payload["model"] = config.model
    client_stream = bool(payload.get("stream", False))
    if client_stream:
        payload["stream"] = True
    else:
        payload["stream"] = True
        options = payload.get("stream_options")
        if isinstance(options, dict):
            options = dict(options)
        else:
            options = {}
        options["include_usage"] = True
        payload["stream_options"] = options
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return client_stream, encoded


async def _aggregate_chat_stream(
    upstream: httpx.Response,
    *,
    model: str,
    request: Request | None = None,
) -> dict[str, Any]:
    response_id: str | None = None
    created: int | None = None
    system_fingerprint: str | None = None
    usage: dict[str, Any] | None = None
    choices: dict[int, dict[str, Any]] = {}
    saw_data = False

    async for line in upstream.aiter_lines():
        if request is not None and await request.is_disconnected():
            raise ClientDisconnectedError()
        if not line:
            continue
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data:
            continue
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        saw_data = True
        if chunk.get("error") is not None:
            error = chunk["error"]
            message = error.get("message") if isinstance(error, dict) else str(error)
            raise UpstreamStreamError(message or "Unbekannter Upstream-Fehler")
        if response_id is None and chunk.get("id"):
            response_id = str(chunk["id"])
        if created is None and isinstance(chunk.get("created"), int):
            created = chunk["created"]
        if system_fingerprint is None and chunk.get("system_fingerprint"):
            system_fingerprint = str(chunk["system_fingerprint"])
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        raw_choices = chunk.get("choices")
        if not isinstance(raw_choices, list):
            continue
        for raw_choice in raw_choices:
            if not isinstance(raw_choice, dict):
                continue
            index = raw_choice.get("index", 0)
            if not isinstance(index, int):
                index = 0
            state = choices.setdefault(
                index,
                {
                    "role": "assistant",
                    "content": [],
                    "reasoning": [],
                    "tool_calls": {},
                    "finish_reason": None,
                },
            )
            delta = raw_choice.get("delta")
            if isinstance(delta, dict):
                if isinstance(delta.get("role"), str):
                    state["role"] = delta["role"]
                if delta.get("content") is not None:
                    state["content"].append(str(delta["content"]))
                if delta.get("reasoning_content") is not None:
                    state["reasoning"].append(str(delta["reasoning_content"]))
                elif delta.get("reasoning") is not None:
                    state["reasoning"].append(str(delta["reasoning"]))
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tool_delta in tool_calls:
                        if not isinstance(tool_delta, dict):
                            continue
                        tool_index = tool_delta.get("index", 0)
                        if not isinstance(tool_index, int):
                            tool_index = 0
                        entry = state["tool_calls"].setdefault(
                            tool_index,
                            {
                                "id": None,
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tool_delta.get("id"):
                            entry["id"] = str(tool_delta["id"])
                        if tool_delta.get("type"):
                            entry["type"] = str(tool_delta["type"])
                        function = tool_delta.get("function")
                        if isinstance(function, dict):
                            if function.get("name") is not None:
                                entry["function"]["name"] += str(function["name"])
                            if function.get("arguments") is not None:
                                entry["function"]["arguments"] += str(function["arguments"])
            if raw_choice.get("finish_reason") is not None:
                state["finish_reason"] = raw_choice["finish_reason"]

    if not saw_data:
        raise UpstreamStreamError("Leere Antwort vom Backend.")

    result_choices: list[dict[str, Any]] = []
    for index in sorted(choices):
        state = choices[index]
        tool_calls = []
        for tool_index in sorted(state["tool_calls"]):
            entry = state["tool_calls"][tool_index]
            tool_calls.append(
                {
                    "id": entry["id"],
                    "type": entry["type"] or "function",
                    "function": {
                        "name": entry["function"]["name"],
                        "arguments": entry["function"]["arguments"],
                    },
                }
            )
        content = "".join(state["content"])
        message: dict[str, Any] = {"role": state["role"]}
        if content or not tool_calls:
            message["content"] = content
        else:
            message["content"] = None
        reasoning = "".join(state["reasoning"])
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = tool_calls
        result_choices.append(
            {
                "index": index,
                "message": message,
                "finish_reason": state["finish_reason"] or "stop",
            }
        )

    if not result_choices:
        raise UpstreamStreamError("Leere Antwort vom Backend.")

    result: dict[str, Any] = {
        "id": response_id or f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": created if created is not None else int(time.time()),
        "model": model,
        "choices": result_choices,
    }
    if system_fingerprint:
        result["system_fingerprint"] = system_fingerprint
    if usage is not None:
        result["usage"] = usage
    return result


async def _proxy_generic(
    request: Request,
    config: RelayConfig,
    transport: httpx.AsyncBaseTransport | None,
) -> Response:
    url = _upstream_target(config.upstream_url, request)
    headers = _build_upstream_headers(request, config)
    body = await request.body() if request.method == "POST" else None
    client = _make_client(transport)
    try:
        upstream_request = client.build_request(
            request.method, url, headers=headers, content=body if body else None
        )
        upstream = await client.send(upstream_request, stream=True)
    except Exception as exc:
        await client.aclose()
        logger.warning("Relay-Proxy-Fehler: %s", type(exc).__name__)
        return _exception_response(exc)

    if upstream.status_code >= 400:
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
            await client.aclose()
        return await _map_upstream_error(upstream.status_code, upstream.headers, content)

    response_headers = _response_headers(upstream)

    async def stream_body() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_bytes():
                if chunk:
                    yield chunk
        except httpx.HTTPError as exc:
            logger.warning("Relay-Stream abgebrochen: %s", type(exc).__name__)
        finally:
            await upstream.aclose()
            await client.aclose()

    return StreamingResponse(
        stream_body(),
        status_code=upstream.status_code,
        headers=response_headers,
        media_type=upstream.headers.get("content-type"),
    )


async def _proxy_chat_completion(
    request: Request,
    config: RelayConfig,
    transport: httpx.AsyncBaseTransport | None,
) -> Response:
    body = await request.body()
    try:
        payload = json.loads(body)
    except ValueError:
        return _json_error(400, "Ungültiger JSON-Body.", code="invalid_json", error_type="invalid_request_error")
    if not isinstance(payload, dict):
        return _json_error(400, "Der JSON-Body muss ein Objekt sein.", code="invalid_json", error_type="invalid_request_error")

    client_stream, encoded = _apply_model_and_stream(payload, config)
    url = _upstream_target(config.upstream_url, request)
    headers = _build_upstream_headers(request, config)
    headers["Content-Type"] = "application/json"
    client = _make_client(transport)
    try:
        upstream_request = client.build_request("POST", url, headers=headers, content=encoded)
        upstream = await client.send(upstream_request, stream=True)
    except Exception as exc:
        await client.aclose()
        logger.warning("Relay-Chat-Fehler: %s", type(exc).__name__)
        return _exception_response(exc)

    if upstream.status_code >= 400:
        try:
            content = await upstream.aread()
        finally:
            await upstream.aclose()
            await client.aclose()
        return await _map_upstream_error(upstream.status_code, upstream.headers, content)

    if client_stream:
        response_headers = _response_headers(upstream)
        response_headers["Cache-Control"] = "no-cache"
        response_headers["X-Accel-Buffering"] = "no"

        async def stream_sse() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    if chunk:
                        yield chunk
            except httpx.HTTPError as exc:
                logger.warning("Upstream-SSE-Stream abgebrochen: %s", type(exc).__name__)
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_sse(),
            status_code=upstream.status_code,
            headers=response_headers,
            media_type="text/event-stream",
        )

    try:
        aggregated = await _aggregate_chat_stream(upstream, model=config.model, request=request)
    except ClientDisconnectedError:
        await upstream.aclose()
        await client.aclose()
        return Response(status_code=499)
    except UpstreamStreamError as exc:
        await upstream.aclose()
        await client.aclose()
        logger.warning("Upstream-Stream-Fehler: %s", type(exc).__name__)
        return _json_error(
            502,
            "Das Backend hat die Antwort nicht vollständig geliefert.",
            code="upstream_stream_error",
        )
    except Exception as exc:
        await upstream.aclose()
        await client.aclose()
        logger.warning("Relay-Chat-Fehler: %s", type(exc).__name__)
        return _exception_response(exc)
    await upstream.aclose()
    await client.aclose()
    return JSONResponse(aggregated)


def create_relay_app(
    state: RelayState,
    *,
    http_transport: httpx.AsyncBaseTransport | None = None,
) -> Starlette:
    async def proxy(request: Request) -> Response:
        path = request.url.path
        if not path.startswith("/v1/") or ".." in path.split("/"):
            return _json_error(
                404,
                "Nur /v1/-Routen werden vom lokalen Relay unterstützt.",
                code="not_found",
                error_type="invalid_request_error",
            )
        config = state.snapshot()
        if config is None:
            return _json_error(
                503,
                "Kein Backend konfiguriert. Bitte einen gültigen Verbindungscode einfügen.",
                code="no_backend",
            )
        if request.method == "POST" and path.rstrip("/") == "/v1/chat/completions":
            return await _proxy_chat_completion(request, config, http_transport)
        return await _proxy_generic(request, config, http_transport)

    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> Response:
        if exc.status_code == 405:
            return _json_error(
                405,
                "Methode nicht erlaubt. Das lokale Relay unterstützt GET und POST.",
                code="method_not_allowed",
                error_type="invalid_request_error",
            )
        return _json_error(
            exc.status_code,
            str(exc.detail) if exc.detail else "Nicht gefunden.",
            code="not_found" if exc.status_code == 404 else "http_error",
            error_type="invalid_request_error",
        )

    return Starlette(
        routes=[Route("/{path:path}", endpoint=proxy, methods=["GET", "POST"])],
        exception_handlers={StarletteHTTPException: http_exception_handler},
    )


class LocalRelayServer:
    """Runs the Starlette relay on loopback in a background thread."""

    def __init__(
        self,
        state: RelayState | None = None,
        *,
        host: str = RELAY_HOST,
        preferred_port: int = DEFAULT_RELAY_PORT,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.state = state or RelayState()
        self.host = host
        self.preferred_port = preferred_port
        self._http_transport = http_transport
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.port: int | None = None

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._thread is not None and self._thread.is_alive()

    def start(self) -> int:
        if self.is_running and self.port is not None:
            return self.port
        port = find_free_port(self.preferred_port, self.host)
        app = create_relay_app(self.state, http_transport=self._http_transport)
        config = uvicorn.Config(
            app,
            host=self.host,
            port=port,
            log_level="warning",
            access_log=False,
            timeout_graceful_shutdown=2,
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, name="local-relay", daemon=True)
        thread.start()
        deadline = time.monotonic() + 5.0
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not server.started:
            server.should_exit = True
            thread.join(timeout=2.0)
            raise RuntimeError("Das lokale Relay konnte nicht gestartet werden.")
        self._server = server
        self._thread = thread
        self.port = port
        return port

    def update_config(self, config: RelayConfig | None) -> None:
        self.state.update(config)

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        if server is not None:
            server.should_exit = True
        if thread is not None:
            thread.join(timeout=5.0)
        self._server = None
        self._thread = None
        self.port = None
