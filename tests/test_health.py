from __future__ import annotations

import httpx

from deepseek_remote.core.health import (
    NO_BACKEND_MESSAGE,
    check_health,
    next_poll_delay,
)


def test_check_health_connected() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "deepseek-v4-uncensored"}]},
        )

    result = check_health(
        "http://127.0.0.1:11435/v1", transport=httpx.MockTransport(handler)
    )
    assert result.connected is True
    assert result.status_code == 200
    assert result.message == "Verbunden"


def test_check_health_missing_model_is_offline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "other"}]})

    result = check_health(
        "http://127.0.0.1:11435/v1", transport=httpx.MockTransport(handler)
    )
    assert result.connected is False
    assert "fehlt" in result.message


def test_check_health_gateway_errors_are_offline() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": {"message": "down"}})

    result = check_health(
        "http://127.0.0.1:11435/v1", transport=httpx.MockTransport(handler)
    )
    assert result.connected is False
    assert result.status_code == 502
    assert result.message == NO_BACKEND_MESSAGE


def test_check_health_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("nope", request=request)

    result = check_health(
        "http://127.0.0.1:11435/v1", transport=httpx.MockTransport(handler)
    )
    assert result.connected is False
    assert result.message == NO_BACKEND_MESSAGE


def test_poll_delay_backoff() -> None:
    assert next_poll_delay(0) == 15.0
    assert next_poll_delay(1) == 30.0
    assert next_poll_delay(2) == 60.0
    assert next_poll_delay(3) == 120.0
    assert next_poll_delay(10) == 120.0
