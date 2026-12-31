from __future__ import annotations

import json

import pytest

from deepseek_remote.core.client_snippets import build_snippets, local_base_url


def test_build_snippets_contains_expected_values() -> None:
    snippets = build_snippets(11435, model="deepseek-v4-uncensored", context=32768)
    assert [snippet.key for snippet in snippets] == [
        "generic",
        "kilo_code",
        "opencode",
        "other_agents",
    ]
    for snippet in snippets:
        assert "http://127.0.0.1:11435/v1" in snippet.text
        assert "deepseek-v4-uncensored" in snippet.text
        assert "32768" in snippet.text
        assert "local" in snippet.text
        assert "remote" not in snippet.text.lower()


def test_opencode_snippet_is_valid_current_schema_shape() -> None:
    snippets = {snippet.key: snippet for snippet in build_snippets(12000, context=16384)}
    config = json.loads(snippets["opencode"].text)
    assert config["$schema"] == "https://opencode.ai/config.json"
    provider = config["providers"]["deepseek-relay"]
    assert provider["package"] == "@opencode/ai/providers/openai-compatible"
    assert provider["settings"]["baseURL"] == "http://127.0.0.1:12000/v1"
    assert provider["settings"]["apiKey"] == "local"
    model = provider["models"]["deepseek-v4-uncensored"]
    assert model["limit"] == {"context": 16384, "output": 8192}
    assert config["model"] == "deepseek-relay/deepseek-v4-uncensored"


def test_kilo_snippet_is_valid_json() -> None:
    snippets = {snippet.key: snippet for snippet in build_snippets(11435)}
    payload = json.loads(snippets["kilo_code"].text)
    assert payload["baseURL"] == local_base_url(11435)
    assert payload["apiKey"] == "local"
    assert payload["model"] == "deepseek-v4-uncensored"
    assert payload["contextWindow"] == 32768


def test_invalid_port_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_snippets(0)
