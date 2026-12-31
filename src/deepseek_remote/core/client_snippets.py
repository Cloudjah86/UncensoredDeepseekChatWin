"""Copyable client configuration snippets for local coding agents.

Snippets only reference the loopback relay and the non-secret placeholder key
``local``.  The remote API key never appears in any snippet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from deepseek_remote.core.connection_code import MODEL_ALIAS

LOCAL_API_KEY = "local"
OPENCODE_SCHEMA_URL = "https://opencode.ai/config.json"
OPENCODE_PROVIDER_ID = "deepseek-relay"
OPENCODE_PACKAGE = "@opencode/ai/providers/openai-compatible"
OPENCODE_OUTPUT_TOKENS = 8192


@dataclass(frozen=True)
class Snippet:
    key: str
    title: str
    description: str
    text: str


def local_base_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/v1"


def build_snippets(
    port: int,
    *,
    model: str = MODEL_ALIAS,
    context: int = 32768,
) -> list[Snippet]:
    if not 1 <= port <= 65535:
        raise ValueError("Ungültiger Port.")
    base_url = local_base_url(port)

    generic_text = "\n".join(
        [
            f"Base URL: {base_url}",
            f"API-Key: {LOCAL_API_KEY}",
            f"Modell: {model}",
            f"Kontextfenster: {context}",
        ]
    )

    kilo_values = json.dumps(
        {
            "provider": "OpenAI-Compatible",
            "baseURL": base_url,
            "apiKey": LOCAL_API_KEY,
            "model": model,
            "contextWindow": context,
        },
        ensure_ascii=False,
        indent=2,
    )

    opencode_config = {
        "$schema": OPENCODE_SCHEMA_URL,
        "providers": {
            OPENCODE_PROVIDER_ID: {
                "name": "DeepSeek Relay (lokal)",
                "env": ["DEEPSEEK_RELAY_API_KEY"],
                "package": OPENCODE_PACKAGE,
                "settings": {
                    "baseURL": base_url,
                    "apiKey": LOCAL_API_KEY,
                },
                "models": {
                    model: {
                        "name": "DeepSeek V4 Uncensored",
                        "limit": {
                            "context": context,
                            "output": OPENCODE_OUTPUT_TOKENS,
                        },
                    }
                },
            }
        },
        "model": f"{OPENCODE_PROVIDER_ID}/{model}",
    }
    opencode_text = json.dumps(opencode_config, ensure_ascii=False, indent=2)

    other_agents_text = "\n".join(
        [
            f"OPENAI_BASE_URL={base_url}",
            f"OPENAI_API_KEY={LOCAL_API_KEY}",
            f"OPENAI_MODEL={model}",
            f"CONTEXT_WINDOW={context}",
        ]
    )

    return [
        Snippet(
            key="generic",
            title="Generisch",
            description=(
                "Für generische OpenAI-kompatible Coding-Agents. Die Werte direkt in den "
                "Provider-Einstellungen eintragen."
            ),
            text=generic_text,
        ),
        Snippet(
            key="kilo_code",
            title="Kilo Code",
            description=(
                "In Kilo Code einen OpenAI-Compatible-Provider anlegen und Base URL, API-Key, "
                "Modell-ID und Kontextfenster wie unten gezeigt eintragen."
            ),
            text=kilo_values,
        ),
        Snippet(
            key="opencode",
            title="OpenCode",
            description=(
                "Inhalt als opencode.json im Projekt speichern. Schema geprüft gegen "
                "https://opencode.ai/config.json (Stand 2026-12). Der lokale Platzhalter-Key "
                "ist kein Geheimnis."
            ),
            text=opencode_text,
        ),
        Snippet(
            key="other_agents",
            title="Andere Agents",
            description=(
                "Generischer Block für Minimax und andere OpenAI-kompatible Agents. Es wird "
                "keine anbieterspezifische Integration zugesichert."
            ),
            text=other_agents_text,
        ),
    ]
