"""Versioned connection code for the remote DeepSeek backend.

A connection code has the shape ``dsv4://v1.<base64url-json>``.  It carries
the remote tunnel URL and the remote API key.  The key is treated like a
password: it is never logged, never written to configuration files and is
masked in UI summaries.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, SecretStr, ValidationError, field_validator

PREFIX = "dsv4://v1."
SCHEME_PREFIX = "dsv4://"

MODEL_ALIAS = "deepseek-v4-uncensored"
ALLOWED_MODELS = frozenset({MODEL_ALIAS})
ALLOWED_PROFILES = frozenset({"9b-q4", "4b-q4"})
ALLOWED_TUNNELS = frozenset({"cloudflare", "ngrok"})
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MIN_CONTEXT_TOKENS = 16384
MAX_CONTEXT_TOKENS = 65536
MIN_API_KEY_LENGTH = 8

_WHITESPACE_RE = re.compile(r"\s+")


class ConnectionCodeError(ValueError):
    """Raised when a connection code is malformed or fails validation."""


class ConnectionCode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    v: int
    url: str
    api_key: SecretStr
    model: str
    profile: str
    context: int
    tunnel: str
    issued_at: str

    @field_validator("v", mode="before")
    @classmethod
    def _validate_version(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Die Version muss die Zahl 1 sein.")
        if value != 1:
            raise ValueError(f"Nicht unterstützte Version: {value}. Unterstützt wird Version 1.")
        return value

    @field_validator("url", mode="before")
    @classmethod
    def _validate_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Die Backend-URL fehlt.")
        text = value.strip()
        if any(ch.isspace() for ch in text):
            raise ValueError("Die Backend-URL enthält Leerzeichen.")
        parts = urlsplit(text)
        scheme = parts.scheme.lower()
        if scheme not in {"https", "http"}:
            raise ValueError("Die Backend-URL muss mit https:// beginnen (http nur für localhost).")
        if parts.username is not None or parts.password is not None or "@" in parts.netloc:
            raise ValueError("Die Backend-URL darf keine eingebetteten Zugangsdaten enthalten.")
        try:
            hostname = parts.hostname
            _ = parts.port
        except ValueError as exc:
            raise ValueError("Die Backend-URL enthält einen ungültigen Port.") from exc
        if not hostname:
            raise ValueError("Die Backend-URL enthält keinen Hostnamen.")
        if scheme == "http" and hostname.lower() not in LOOPBACK_HOSTS:
            raise ValueError("Unverschlüsseltes http ist nur für localhost erlaubt.")
        if parts.path not in {"", "/"} or parts.query or parts.fragment:
            raise ValueError("Die Backend-URL darf keinen Pfad, keine Query und kein Fragment enthalten.")
        return f"{scheme}://{parts.netloc}"

    @field_validator("api_key", mode="before")
    @classmethod
    def _validate_api_key(cls, value: Any) -> Any:
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if not isinstance(value, str) or not value:
            raise ValueError("Der API-Key fehlt.")
        if len(value) < MIN_API_KEY_LENGTH:
            raise ValueError("Der API-Key ist zu kurz.")
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise ValueError("Der API-Key enthält unzulässige Zeichen.")
        return value

    @field_validator("model", mode="before")
    @classmethod
    def _validate_model(cls, value: Any) -> str:
        if not isinstance(value, str) or value not in ALLOWED_MODELS:
            raise ValueError(
                f"Unbekanntes Modell: {value!r}. Erlaubt ist nur '{MODEL_ALIAS}'."
            )
        return value

    @field_validator("profile", mode="before")
    @classmethod
    def _validate_profile(cls, value: Any) -> str:
        if not isinstance(value, str) or value not in ALLOWED_PROFILES:
            raise ValueError("Unbekanntes Profil. Erlaubt sind '9b-q4' und '4b-q4'.")
        return value

    @field_validator("context", mode="before")
    @classmethod
    def _validate_context(cls, value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("Der Kontextwert muss eine ganze Zahl sein.")
        if value < MIN_CONTEXT_TOKENS or value > MAX_CONTEXT_TOKENS:
            raise ValueError(
                f"Der Kontextwert muss zwischen {MIN_CONTEXT_TOKENS} und {MAX_CONTEXT_TOKENS} liegen."
            )
        return value

    @field_validator("tunnel", mode="before")
    @classmethod
    def _validate_tunnel(cls, value: Any) -> str:
        if not isinstance(value, str) or value not in ALLOWED_TUNNELS:
            raise ValueError("Unbekannter Tunnel. Erlaubt sind 'cloudflare' und 'ngrok'.")
        return value

    @field_validator("issued_at", mode="before")
    @classmethod
    def _validate_issued_at(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("issued_at fehlt.")
        text = value.strip()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("issued_at ist kein gültiger ISO-8601-Zeitstempel.") from exc
        if parsed.tzinfo is None:
            raise ValueError("issued_at muss eine Zeitzone enthalten.")
        return text

    @property
    def api_key_value(self) -> str:
        return self.api_key.get_secret_value()

    @property
    def host(self) -> str:
        return urlsplit(self.url).netloc

    def to_code(self) -> str:
        payload = {
            "v": self.v,
            "url": self.url,
            "api_key": self.api_key_value,
            "model": self.model,
            "profile": self.profile,
            "context": self.context,
            "tunnel": self.tunnel,
            "issued_at": self.issued_at,
        }
        return encode_connection_payload(payload)

    def masked_summary(self) -> str:
        return f"{self.host} · {self.model} · {self.profile} · {self.context} Token"


def encode_connection_payload(payload: dict[str, Any]) -> str:
    """Validate a payload and encode it as a connection code."""
    code = ConnectionCode.model_validate(payload)
    raw = json.dumps(payload_for_encoding(code), separators=(",", ":"), ensure_ascii=False)
    token = base64.urlsafe_b64encode(raw.encode("utf-8")).decode("ascii").rstrip("=")
    return PREFIX + token


def payload_for_encoding(code: ConnectionCode) -> dict[str, Any]:
    return {
        "v": code.v,
        "url": code.url,
        "api_key": code.api_key_value,
        "model": code.model,
        "profile": code.profile,
        "context": code.context,
        "tunnel": code.tunnel,
        "issued_at": code.issued_at,
    }


def parse_connection_code(raw: str) -> ConnectionCode:
    """Parse and validate a connection code.

    Raises :class:`ConnectionCodeError` with a user-readable German message.
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ConnectionCodeError("Bitte einen Verbindungscode einfügen.")
    compact = _WHITESPACE_RE.sub("", raw)
    if not compact.startswith(SCHEME_PREFIX):
        raise ConnectionCodeError("Ungültiges Format: Der Code muss mit 'dsv4://v1.' beginnen.")
    if not compact.startswith(PREFIX):
        raise ConnectionCodeError("Nicht unterstützte Code-Version: Der Code muss mit 'dsv4://v1.' beginnen.")
    token = compact[len(PREFIX) :]
    token_match = re.fullmatch(r"([A-Za-z0-9_-]+)(={0,2})", token)
    if not token_match:
        raise ConnectionCodeError("Der Verbindungscode ist beschädigt (ungültige Base64url-Daten).")
    token = token_match.group(1)
    padded = token + "=" * (-len(token) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (binascii.Error, ValueError, UnicodeDecodeError) as exc:
        raise ConnectionCodeError("Der Verbindungscode ist beschädigt (Base64/JSON ungültig).") from exc
    if not isinstance(payload, dict):
        raise ConnectionCodeError("Der Verbindungscode enthält kein gültiges JSON-Objekt.")
    try:
        return ConnectionCode.model_validate(payload)
    except ValidationError as exc:
        raise ConnectionCodeError(_format_validation_error(exc)) from exc


def _format_validation_error(exc: ValidationError) -> str:
    first = exc.errors()[0]
    location = ".".join(str(part) for part in first.get("loc", ())) or "Verbindungscode"
    error_type = first.get("type", "")
    if error_type == "missing":
        return f"Pflichtfeld fehlt: {location}."
    if error_type == "extra_forbidden":
        return f"Unerwartetes Feld im Verbindungscode: {location}."
    message = str(first.get("msg", "Ungültiger Wert."))
    prefix = "Value error, "
    if message.startswith(prefix):
        message = message[len(prefix) :]
    return f"Verbindungscode ungültig ({location}): {message}"


def mask_secret(value: str | None) -> str:
    if not value:
        return "nicht gesetzt"
    return "••••••••"
