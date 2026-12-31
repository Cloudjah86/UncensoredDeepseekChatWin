"""Persistent configuration store.

Non-secret metadata is written to ``%APPDATA%\\UncensoredDeepseekChatWin\\config.json``.
The remote API key is stored exclusively in the Windows Credential Manager via
``keyring`` and never in the JSON file or in logs.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, field_validator

from deepseek_remote import APP_NAME
from deepseek_remote.core.connection_code import (
    ALLOWED_PROFILES,
    ALLOWED_TUNNELS,
    MAX_CONTEXT_TOKENS,
    MIN_CONTEXT_TOKENS,
    MODEL_ALIAS,
    ConnectionCode,
)

DEFAULT_RELAY_PORT = 11435
KEYRING_SERVICE = APP_NAME
KEYRING_USERNAME = "backend-api-key"
DEFAULT_CONTEXT_TOKENS = 32768


class ConfigStoreError(RuntimeError):
    """Raised when configuration or credential storage fails."""


class KeyringLike(Protocol):
    def get_password(self, service_name: str, username: str) -> str | None: ...

    def set_password(self, service_name: str, username: str, password: str) -> None: ...

    def delete_password(self, service_name: str, username: str) -> None: ...


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str | None = None
    model: str = MODEL_ALIAS
    profile: str | None = None
    context: int = DEFAULT_CONTEXT_TOKENS
    tunnel: str | None = None
    port: int = DEFAULT_RELAY_PORT
    issued_at: str | None = None

    @field_validator("profile")
    @classmethod
    def _validate_profile(cls, value: str | None) -> str | None:
        if value is not None and value not in ALLOWED_PROFILES:
            raise ValueError("Unbekanntes Profil.")
        return value

    @field_validator("tunnel")
    @classmethod
    def _validate_tunnel(cls, value: str | None) -> str | None:
        if value is not None and value not in ALLOWED_TUNNELS:
            raise ValueError("Unbekannter Tunnel.")
        return value

    @field_validator("context")
    @classmethod
    def _validate_context(cls, value: int) -> int:
        if value < MIN_CONTEXT_TOKENS or value > MAX_CONTEXT_TOKENS:
            raise ValueError("Kontextwert außerhalb des erlaubten Bereichs.")
        return value

    @field_validator("port")
    @classmethod
    def _validate_port(cls, value: int) -> int:
        if value < 1024 or value > 65535:
            raise ValueError("Port außerhalb des erlaubten Bereichs.")
        return value

    @property
    def has_backend_url(self) -> bool:
        return bool(self.url)


def app_data_dir() -> Path:
    base = os.environ.get("APPDATA")
    if base:
        return Path(base) / APP_NAME
    return Path.home() / ".config" / APP_NAME


def local_app_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / APP_NAME
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(xdg_state) / APP_NAME
    return Path.home() / ".local" / "state" / APP_NAME


def logs_dir() -> Path:
    return local_app_data_dir() / "logs"


class ConfigStore:
    def __init__(
        self,
        config_dir: Path | None = None,
        keyring_backend: KeyringLike | None = None,
    ) -> None:
        self._config_dir = Path(config_dir) if config_dir is not None else app_data_dir()
        self._keyring_backend = keyring_backend

    @property
    def config_path(self) -> Path:
        return self._config_dir / "config.json"

    def _keyring(self) -> KeyringLike:
        if self._keyring_backend is not None:
            return self._keyring_backend
        try:
            import keyring
        except Exception as exc:  # pragma: no cover - dependency missing
            raise ConfigStoreError("Der Windows Credential Manager (keyring) ist nicht verfügbar.") from exc
        return keyring

    def load(self) -> AppConfig:
        path = self.config_path
        if not path.exists():
            return AppConfig()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return AppConfig()
            return AppConfig.model_validate(data)
        except (OSError, ValueError):
            return AppConfig()

    def save(self, config: AppConfig) -> None:
        try:
            self._config_dir.mkdir(parents=True, exist_ok=True)
            payload = config.model_dump(mode="json")
            payload.pop("api_key", None)
            serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            fd, tmp_name = tempfile.mkstemp(
                prefix=".config-", suffix=".tmp", dir=str(self._config_dir)
            )
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(serialized)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp_name, self.config_path)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except OSError as exc:
            raise ConfigStoreError("Die Konfigurationsdatei konnte nicht gespeichert werden.") from exc

    def get_api_key(self) -> str | None:
        try:
            return self._keyring().get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        except ConfigStoreError:
            raise
        except Exception as exc:
            raise ConfigStoreError("Der Remote-Key konnte nicht aus dem Credential Manager gelesen werden.") from exc

    def set_api_key(self, value: str) -> None:
        try:
            self._keyring().set_password(KEYRING_SERVICE, KEYRING_USERNAME, value)
        except ConfigStoreError:
            raise
        except Exception as exc:
            raise ConfigStoreError("Der Remote-Key konnte nicht im Credential Manager gespeichert werden.") from exc

    def delete_api_key(self) -> None:
        try:
            self._keyring().delete_password(KEYRING_SERVICE, KEYRING_USERNAME)
        except ConfigStoreError:
            raise
        except Exception as exc:
            raise ConfigStoreError("Der Remote-Key konnte nicht aus dem Credential Manager entfernt werden.") from exc

    def save_connection(self, code: ConnectionCode, port: int | None = None) -> AppConfig:
        existing = self.load()
        config = AppConfig(
            url=code.url,
            model=code.model,
            profile=code.profile,
            context=code.context,
            tunnel=code.tunnel,
            port=port if port is not None else existing.port,
            issued_at=code.issued_at,
        )
        self.set_api_key(code.api_key_value)
        self.save(config)
        return config

    def has_credentials(self) -> bool:
        config = self.load()
        if not config.url:
            return False
        try:
            return bool(self.get_api_key())
        except ConfigStoreError:
            return False
