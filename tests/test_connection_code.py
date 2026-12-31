from __future__ import annotations

import base64
import json

import pytest

from deepseek_remote.core.connection_code import (
    PREFIX,
    ConnectionCode,
    ConnectionCodeError,
    encode_connection_payload,
    parse_connection_code,
)

VALID_PAYLOAD = {
    "v": 1,
    "url": "https://example.trycloudflare.com",
    "api_key": "remote-secret-key-1234",
    "model": "deepseek-v4-uncensored",
    "profile": "9b-q4",
    "context": 32768,
    "tunnel": "cloudflare",
    "issued_at": "2026-12-31T00:00:00Z",
}


def raw_code(overrides: dict | None = None) -> str:
    payload = dict(VALID_PAYLOAD)
    if overrides:
        payload.update(overrides)
    encoded = base64.urlsafe_b64encode(
        json.dumps(payload).encode("utf-8")
    ).decode("ascii").rstrip("=")
    return PREFIX + encoded


def make_code(overrides: dict | None = None) -> str:
    payload = dict(VALID_PAYLOAD)
    if overrides:
        payload.update(overrides)
    return encode_connection_payload(payload)


def test_roundtrip_code() -> None:
    code = make_code()
    assert code.startswith(PREFIX)
    parsed = parse_connection_code(code)
    assert isinstance(parsed, ConnectionCode)
    assert parsed.url == VALID_PAYLOAD["url"]
    assert parsed.api_key_value == VALID_PAYLOAD["api_key"]
    assert parsed.model == "deepseek-v4-uncensored"
    assert parsed.profile == "9b-q4"
    assert parsed.context == 32768
    assert parsed.tunnel == "cloudflare"
    assert parsed.to_code() == code


def test_whitespace_and_padding_are_tolerated() -> None:
    code = make_code()
    token = code[len(PREFIX) :]
    padded = PREFIX + token + "=" * (-len(token) % 4)
    assert parse_connection_code(f"  {padded[:20]}\n{padded[20:]}  ").api_key_value == VALID_PAYLOAD["api_key"]


def test_localhost_http_is_allowed() -> None:
    parsed = parse_connection_code(make_code({"url": "http://localhost:8080/"}))
    assert parsed.url == "http://localhost:8080"
    parsed = parse_connection_code(make_code({"url": "http://127.0.0.1:8080"}))
    assert parsed.url == "http://127.0.0.1:8080"


@pytest.mark.parametrize(
    "payload",
    [
        {"url": "http://example.com"},
        {"url": "https://user:pass@example.com"},
        {"url": "https://example.com/path"},
        {"url": "https://example.com?x=1"},
        {"url": "ftp://example.com"},
        {"model": "other-model"},
        {"profile": "27b-q4"},
        {"context": 8192},
        {"context": 131072},
        {"context": "32768"},
        {"tunnel": "other"},
        {"issued_at": "not-a-date"},
        {"issued_at": "2026-12-31T00:00:00"},
        {"v": 2},
        {"api_key": "short"},
        {"api_key": "has whitespace in key"},
    ],
)
def test_invalid_payloads_are_rejected(payload: dict) -> None:
    with pytest.raises(ConnectionCodeError) as excinfo:
        parse_connection_code(raw_code(payload))
    assert str(excinfo.value)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "dsv4://v2.abc",
        "dsv4://v1.",
        "dsv4://v1.not-base64!!",
        "dsv4://v1." + base64.urlsafe_b64encode(b"no json").decode().rstrip("="),
        "dsv4://v1." + base64.urlsafe_b64encode(b"[]").decode().rstrip("="),
    ],
)
def test_malformed_codes_are_rejected(raw: str) -> None:
    with pytest.raises(ConnectionCodeError):
        parse_connection_code(raw)


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ConnectionCodeError) as excinfo:
        parse_connection_code(raw_code({"extra": "value"}))
    assert "Unerwartetes Feld" in str(excinfo.value)


def test_secret_is_masked_in_summary() -> None:
    parsed = parse_connection_code(make_code())
    assert VALID_PAYLOAD["api_key"] not in parsed.masked_summary()
    assert "deepseek-v4-uncensored" in parsed.masked_summary()
