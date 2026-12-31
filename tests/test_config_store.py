from __future__ import annotations

import json
from pathlib import Path

import pytest

from deepseek_remote.core.config_store import (
    KEYRING_SERVICE,
    KEYRING_USERNAME,
    AppConfig,
    ConfigStore,
    ConfigStoreError,
)
from deepseek_remote.core.connection_code import parse_connection_code

from tests.test_connection_code import VALID_PAYLOAD, make_code


class FakeKeyring:
    def __init__(self) -> None:
        self.passwords: dict[tuple[str, str], str] = {}
        self.deleted: list[tuple[str, str]] = []

    def get_password(self, service_name: str, username: str) -> str | None:
        return self.passwords.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        self.passwords[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self.deleted.append((service_name, username))
        self.passwords.pop((service_name, username), None)


class FailingKeyring:
    def get_password(self, service_name: str, username: str) -> str | None:
        raise RuntimeError("keyring kaputt")

    def set_password(self, service_name: str, username: str, password: str) -> None:
        raise RuntimeError("keyring kaputt")

    def delete_password(self, service_name: str, username: str) -> None:
        raise RuntimeError("keyring kaputt")


def test_save_connection_keeps_key_out_of_config(tmp_path: Path) -> None:
    keyring = FakeKeyring()
    store = ConfigStore(tmp_path, keyring_backend=keyring)
    code = parse_connection_code(make_code())
    config = store.save_connection(code)
    assert config.url == code.url
    assert config.model == code.model
    assert config.profile == "9b-q4"
    assert config.context == 32768
    assert config.port == 11435
    assert keyring.passwords[(KEYRING_SERVICE, KEYRING_USERNAME)] == code.api_key_value
    raw = store.config_path.read_text(encoding="utf-8")
    assert VALID_PAYLOAD["api_key"] not in raw
    assert "api_key" not in json.loads(raw)
    assert store.get_api_key() == VALID_PAYLOAD["api_key"]
    assert store.load().url == code.url
    assert store.has_credentials() is True


def test_port_is_preserved_and_can_be_overridden(tmp_path: Path) -> None:
    keyring = FakeKeyring()
    store = ConfigStore(tmp_path, keyring_backend=keyring)
    store.save(AppConfig(url="https://old.example", port=12000))
    code = parse_connection_code(make_code())
    config = store.save_connection(code)
    assert config.port == 12000
    config = store.save_connection(code, port=12001)
    assert config.port == 12001


def test_corrupt_config_falls_back_to_defaults(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path, keyring_backend=FakeKeyring())
    tmp_path.mkdir(exist_ok=True)
    store.config_path.write_text("{not valid json", encoding="utf-8")
    config = store.load()
    assert config == AppConfig()
    assert store.has_credentials() is False


def test_keyring_errors_are_wrapped(tmp_path: Path) -> None:
    store = ConfigStore(tmp_path, keyring_backend=FailingKeyring())
    with pytest.raises(ConfigStoreError):
        store.get_api_key()
    with pytest.raises(ConfigStoreError):
        store.set_api_key("some-key")
    with pytest.raises(ConfigStoreError):
        store.delete_api_key()
    assert store.has_credentials() is False


def test_delete_api_key(tmp_path: Path) -> None:
    keyring = FakeKeyring()
    store = ConfigStore(tmp_path, keyring_backend=keyring)
    store.set_api_key("abc12345")
    assert store.get_api_key() == "abc12345"
    store.delete_api_key()
    assert store.get_api_key() is None
    assert (KEYRING_SERVICE, KEYRING_USERNAME) in keyring.deleted
