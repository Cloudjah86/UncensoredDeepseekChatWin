"""Backend status checks against the local relay's ``/v1/models`` endpoint."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx

from deepseek_remote.core.client_snippets import LOCAL_API_KEY
from deepseek_remote.core.connection_code import MODEL_ALIAS

HEALTH_POLL_INTERVAL = 15.0
HEALTH_MAX_BACKOFF = 120.0
NO_BACKEND_MESSAGE = (
    "Backend nicht erreichbar. Die Sitzung ist beendet oder der Verbindungscode ist veraltet."
)


@dataclass(frozen=True)
class HealthResult:
    connected: bool
    message: str
    status_code: int | None = None
    checked_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def check_health(
    base_url: str,
    *,
    model: str = MODEL_ALIAS,
    timeout: float = 5.0,
    transport: httpx.BaseTransport | None = None,
    api_key: str = LOCAL_API_KEY,
) -> HealthResult:
    """Check ``/v1/models`` on the local relay and verify the stable alias."""
    endpoint = base_url.rstrip("/") + "/models"
    try:
        with httpx.Client(timeout=timeout, transport=transport, trust_env=False) as client:
            response = client.get(endpoint, headers={"Authorization": f"Bearer {api_key}"})
    except httpx.TimeoutException:
        return HealthResult(False, "Zeitüberschreitung bei der Statusprüfung.")
    except httpx.HTTPError:
        return HealthResult(False, NO_BACKEND_MESSAGE)

    if response.status_code == 200:
        try:
            payload = response.json()
        except ValueError:
            return HealthResult(False, "Ungültige Antwort bei der Statusprüfung.", 200)
        data = payload.get("data") if isinstance(payload, dict) else None
        model_ids = {
            entry.get("id")
            for entry in data or []
            if isinstance(entry, dict) and isinstance(entry.get("id"), str)
        }
        if model in model_ids:
            return HealthResult(True, "Verbunden", 200)
        return HealthResult(
            False,
            f"Backend erreichbar, aber das Modell '{model}' fehlt.",
            200,
        )
    if response.status_code in (502, 503, 504):
        return HealthResult(False, NO_BACKEND_MESSAGE, response.status_code)
    return HealthResult(
        False,
        f"Statusprüfung fehlgeschlagen (HTTP {response.status_code}).",
        response.status_code,
    )


def next_poll_delay(
    consecutive_failures: int,
    *,
    base_interval: float = HEALTH_POLL_INTERVAL,
    max_interval: float = HEALTH_MAX_BACKOFF,
) -> float:
    """Return 15 seconds on success and exponential backoff after failures."""
    if consecutive_failures <= 0:
        return base_interval
    return float(min(max_interval, base_interval * (2**consecutive_failures)))
