# Uncensored DeepSeek Chat Win

Windows-Desktop-App, die ein Online-LLM (uncensored 4B-/9B-Distillat aus
[`pengsonal/DeepSeek-V4-All-Devices-GGUF`](https://huggingface.co/pengsonal/DeepSeek-V4-All-Devices-GGUF))
über einen temporären Colab-/Kaggle-Backend-Tunnel als **stabilen, lokalen OpenAI-kompatiblen
Endpoint** für Kilo Code, OpenCode und andere OpenAI-kompatible Coding-Agents bereitstellt.

Der lokale Endpoint bleibt über Backend-Neustarts hinweg gleich. Nach einem Neustart des Notebooks
wird nur ein neuer Verbindungscode in die App eingefügt; die Agent-Konfiguration muss nicht
geändert werden.

> **Sicherheits- und Qualitätshinweise**
>
> - Free-Tier-Sitzungen in Colab/Kaggle sind zeitlich begrenzt und nicht garantiert verfügbar.
> - Code und Prompts laufen über einen Drittanbieter-Tunnel (Cloudflare Quick Tunnel bzw. ngrok).
> - Das Modell ist ein 4B-/9B-Qwen3.5-Distillat, **nicht** das vollständige DeepSeek V4, und liefert
>   keine garantierte Coding-Qualität.
> - Uncensored-Ausgaben können falschen oder schädlichen Code enthalten und müssen geprüft werden.
> - Der Verbindungscode enthält den Remote-Key und ist wie ein Passwort zu behandeln. Der Code wird
>   nicht geloggt und nicht in Snippets oder `config.json` gespeichert.
> - Der Windows-Installer ist **nicht code-signiert**. Windows SmartScreen kann deshalb warnen.

## Architektur

```text
Kilo Code / OpenCode / Agent
        │  http://127.0.0.1:11435/v1  (stabil, nur Loopback)
        ▼
Windows-App: lokales Relay (Starlette/Uvicorn)
        │  HTTPS + Bearer-Token des Remote-Backends
        ▼
Cloudflare Quick Tunnel oder ngrok
        ▼
Colab/Kaggle: llama-server auf 127.0.0.1:8080
        ▼
9B/4B UNCENSORED GGUF, Q4_K_M, 32.768 Kontext
```

Das Relay bindet ausschließlich an `127.0.0.1`. Standardport ist `11435`; ist dieser belegt, wird
der nächste freie Port gewählt und in der App angezeigt. Der Remote-Key bleibt im Besitz der App;
Agents sprechen nur mit dem lokalen Relay und verwenden den Platzhalter-Key `local`.

## Voraussetzungen

- Windows 10/11 (64-bit) für die App.
- Google Colab mit GPU-Runtime (T4 oder besser) **oder** Kaggle mit aktiviertem GPU-Accelerator und
  Internetzugang.
- 9B-Profil (`9b-q4`, Standard): ca. 12 GB VRAM.
- 4B-Profil (`4b-q4`): ca. 6 GB VRAM.
- Für ngrok zusätzlich ein ngrok-Authtoken (Secret `NGROK_AUTHTOKEN` in Colab/Kaggle oder
  Umgebungsvariable `NGROK_AUTHTOKEN`).
- Der Launcher prüft die GPU über `nvidia-smi` und bricht bei zu wenig VRAM mit einer Empfehlung für
  das 4B-Profil ab.

## Schnellstart

### 1. Backend starten (Colab oder Kaggle)

1. Notebook öffnen:
   - Colab: [`notebooks/DeepSeek_Backend.ipynb`](https://colab.research.google.com/github/Cloudjah86/UncensoredDeepseekChatWin/blob/main/notebooks/DeepSeek_Backend.ipynb)
   - GitHub: [`notebooks/DeepSeek_Backend.ipynb`](https://github.com/Cloudjah86/UncensoredDeepseekChatWin/blob/main/notebooks/DeepSeek_Backend.ipynb)
   - Kaggle: **Import Notebook** wählen und die GitHub-URL des Notebooks einfügen; GPU-Accelerator
     und Internet aktivieren.
2. In der Konfigurationszelle Werte setzen:

   ```python
   PROFILE = "9b-q4"          # oder "4b-q4"
   TUNNEL = "cloudflare"      # oder "ngrok"
   CONTEXT_TOKENS = 32768     # erlaubt: 16384 bis 65536
   ```

3. Für ngrok in Colab bzw. Kaggle ein Secret `NGROK_AUTHTOKEN` anlegen. Der Token wird nicht
   ausgegeben.
4. **Run all** ausführen. Der Launcher:
   - lädt Modell und gepinnte Binaries mit Prüfsummenprüfung,
   - startet `llama-server` nur auf `127.0.0.1:8080` mit zufälligem API-Key,
   - öffnet den Tunnel,
   - testet über die öffentliche URL `/v1/models`, eine nicht-streamende und eine streamende Chat
     Completion sowie einen echten Tool-Call (`get_weather`),
   - gibt **erst nach erfolgreichem Selbsttest** einen Verbindungscode (`dsv4://v1...`) aus.

Der letzte Notebook-Block bleibt aktiv, solange das Backend läuft. Wird die Sitzung beendet, wird
der Code ungültig; es gibt keinen automatischen Reconnect.

### 2. Windows-App verwenden

Die App wird über die GitHub-Actions-Artefakte gebaut (siehe unten). Installation erfolgt pro
Benutzer ohne Administratorrechte nach `%LOCALAPPDATA%\Programs\UncensoredDeepseekChatWin`.

Konfiguration und Logs liegen unter `%APPDATA%\UncensoredDeepseekChatWin\config.json` bzw.
`%LOCALAPPDATA%\UncensoredDeepseekChatWin\logs\`. Die App führt durch vier Schritte:

1. **Backend starten** – Anleitung und Links zu Colab/Kaggle/Notebook.
2. **Verbindungscode einfügen** – Code wird maskiert eingegeben; der Remote-Key wird im Windows
   Credential Manager gespeichert. URL, Modell, Profil, Kontext und Port stehen in
   `%APPDATA%\UncensoredDeepseekChatWin\config.json`.
3. **Status prüfen** – Anzeige von „Verbunden“/„Offline“ und des lokalen Endpoints; regelmäßige
   Prüfung gegen `/v1/models` mit Backoff nach Fehlern.
4. **Agent konfigurieren** – kopierbare Snippets für Generisch, Kilo Code, OpenCode und andere
   Agents.

### 3. Agent konfigurieren

Generische Werte (tatsächlicher Port aus der App):

```text
Base URL: http://127.0.0.1:11435/v1
API-Key: local
Modell: deepseek-v4-uncensored
Kontextfenster: 32768
```

- **Kilo Code:** OpenAI-Compatible-Provider anlegen; Base URL, API-Key `local`, Modell-ID
  `deepseek-v4-uncensored` und Kontextfenster aus dem Snippet übernehmen.
- **OpenCode:** Das erzeugte `opencode.json` im Projekt speichern. Das Snippet wurde gegen das
  aktuelle OpenCode-Schema (`https://opencode.ai/config.json`, Stand 2026-12) geprüft und nutzt den
  `providers`-Block mit `@opencode/ai/providers/openai-compatible`.
- **Minimax/andere Agents:** generischer Block; es wird keine anbieterspezifische Integration
  zugesichert.

Die App ändert keine Agent-Konfigurationen automatisch. Snippets enthalten ausschließlich die lokale
Relay-URL und den Platzhalter-Key `local`, niemals den Remote-Key.

## Verhalten des lokalen Relays

- Leitet `GET`/`POST` unter `/v1/` an die konfigurierte Upstream-Origin weiter, insbesondere
  `/v1/models`, `/v1/chat/completions` und weitere `/v1`-Routen. Andere Pfade werden abgelehnt.
- Ersetzt das lokale `Authorization`-Header durch den Remote-Bearer-Key; Tool-Definitionen,
  Tool-Ergebnisse und Streaming werden durchgereicht.
- **Streaming-Clients** erhalten SSE-Deltas ohne Pufferung.
- **Nicht-streamende Chat-Requests** ruft das Relay immer als Stream beim Backend auf und setzt die
  SSE-Deltas zu einer vollständigen Chat-Completion zusammen (Content, `reasoning_content`,
  Tool-Calls, `finish_reason`, Usage). Dadurch bleiben lange Antworten unterwegs aktiv und laufen
  nicht in Tunnel-Timeouts.
- Bei Upstream-Fehlern werden JSON-Fehler durchgereicht. Verbindungs-/Timeout-Fehler sowie
  HTML-Fehlerseiten des Tunnels (502/503/504/524) werden in OpenAI-Fehler im Format
  `{"error": {"message", "type", "param", "code"}}` mit passendem HTTP-Status (502/503/504) gemappt.
- Keine automatischen Wiederholungen von Chat-Completion-Requests. Bricht der Agent ab, wird die
  Upstream-Anfrage abgebrochen.
- Bei nicht erreichbarem Backend zeigt die App „Offline“ und meldet „Sitzung beendet oder Code
  veraltet“; es wird kein Reconnect vorgetäuscht.

## Backend-Details

- **Modell:** [`pengsonal/DeepSeek-V4-All-Devices-GGUF`](https://huggingface.co/pengsonal/DeepSeek-V4-All-Devices-GGUF),
  gepinnte Revision `c9c3133638a9828115a8d02c203587867bc7a608`.
  - 9B: `DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic.Q4_K_M.gguf`
  - 4B: `DeepSeek-V4-Pro-Qwen3.5-4B-UNCENSORED-heretic.Q4_K_M.gguf`
  - Integritätsprüfung über die von Hugging Face gelieferten LFS-Metadaten (SHA-256/Größe).
- **llama.cpp:** Release `b13368`, Linux-x64-CUDA-12.8-Binary plus passende CUDA-Runtime, Downloads
  mit Release-Prüfsummen verifiziert.
- **Startbefehl:** `LLAMA_API_KEY` wird ausschließlich als Umgebungsvariable gesetzt; der
  `llama-server` läuft mit `--host 127.0.0.1 --port 8080 --ctx-size <CONTEXT_TOKENS> --parallel 1
  -ngl 99 --jinja --no-webui --cors-origins localhost --reasoning-format deepseek
  --sse-ping-interval 15`.
- **Tunnel:** Cloudflare Quick Tunnel mit gepinntem `cloudflared` (`2026.12.2`) oder ngrok
  (`3.39.17`) mit Token aus Secret/Umgebungsvariable.
- **Selbsttest vor Codeausgabe:** `/v1/models`, nicht-streamende und streamende Chat Completion
  sowie Tool-Call `get_weather` (maximal zwei Versuche). Scheitert der Tool-Call, wird kein Code
  ausgegeben und die Chat-Template-/Parser-Konfiguration muss korrigiert werden; der Test wird nicht
  umgangen.
- **Fehlerverhalten:** Gestartete Kindprozesse werden beendet; gekürzte Logs und nächster Schritt
  werden ausgegeben, keine Secrets. Bei OOM gibt es die Empfehlung, `PROFILE = "4b-q4"` zu wählen,
  aber keinen automatischen Profilwechsel.

## Installation und Build

Windows-Builds erfolgen wegen der Linux-Entwicklungsumgebung über GitHub Actions
(`.github/workflows/windows.yml`):

1. Tests mit `pytest` auf `windows-latest` (Python 3.12).
2. PyInstaller-One-Folder-Build über `packaging/windows.spec`.
3. Inno-Setup-Installer über `packaging/windows.iss` (`PrivilegesRequired=lowest`, Installation pro
   Benutzer).
4. Upload von Installer und `.sha256`-Checksumme als Workflow-Artefakt.

Der Installer ist nicht code-signiert. SmartScreen kann beim ersten Start eine Warnung anzeigen;
die Checksumme des Artefakts wird mit veröffentlicht.

### Entwicklung und Tests

```bash
python -m pip install -e ".[dev]"
pytest
```

Der Testumfang deckt u. a. Verbindungscode-Codec und Validierung, Konfigurationsspeicher mit
Fake-Keyring, Snippet-Erzeugung, Relay-Verhalten gegen einen Mock-Upstream (Auth-Ersetzung,
SSE-Durchreichung ohne Pufferung, Aggregation inkl. Tool-Calls/Reasoning/Usage, Modell-Rewrite,
Fehlerabbildung, Client-Abbruch, keine Secrets in Logs) sowie Backend-Hilfsfunktionen
(Profil-/Kontextvalidierung, VRAM-Preflight, Checksummen/Resume, Tunnel-URL-Parsing,
Verbindungscode-Erzeugung) ab.

### Manuelle Prüfung auf echter Hardware

1. Colab mit T4 und Kaggle mit GPU-Accelerator: Notebook „Run all“ für 9B und 4B ausführen; der
   Selbsttest inklusive Tool-Call muss bestehen.
2. Installer auf Windows 11 starten, Verbindungscode einfügen, `/v1/models` und eine gestreamte
   Anfrage über das lokale Relay prüfen.
3. OpenCode und Kilo Code mit den erzeugten Snippets in einem kleinen Testprojekt verwenden und
   einen Tool-Aufruf auslösen.
4. Backend-Sitzung beenden, neues Notebook starten, neuen Code einfügen und ohne Änderung der
   Agent-Konfiguration weiterarbeiten.
5. Backend abschalten: Status wird „Offline“, Requests liefern 502 im OpenAI-Format.
6. Prüfen, dass der Remote-Key weder in `config.json` noch in Logs oder Snippets auftaucht.

## Projektstruktur

```text
backend/launcher.py
notebooks/DeepSeek_Backend.ipynb
src/deepseek_remote/__main__.py
src/deepseek_remote/app.py
src/deepseek_remote/ui/main_window.py
src/deepseek_remote/core/connection_code.py
src/deepseek_remote/core/config_store.py
src/deepseek_remote/core/local_relay.py
src/deepseek_remote/core/client_snippets.py
src/deepseek_remote/core/health.py
tests/
packaging/windows.iss
packaging/windows.spec
.github/workflows/windows.yml
README.md
pyproject.toml
```

## Fehlerbehebung

| Problem | Lösung |
| --- | --- |
| „Keine CUDA-GPU erkannt“ | In Colab Laufzeit → GPU-Runtime wählen; in Kaggle GPU-Accelerator aktivieren. |
| „Zu wenig VRAM“ / OOM | `PROFILE = "4b-q4"` im Notebook wählen und Notebook neu starten. Kein automatischer Wechsel. |
| Status „Offline“ | Backend-Sitzung ist beendet oder der Code ist veraltet. Neues Notebook starten, neuen Code einfügen. |
| „Verbindungscode ungültig“ | Code vollständig kopieren; er muss mit `dsv4://v1.` beginnen und darf nicht gekürzt sein. |
| Tool-Call-Selbsttest scheitert | Chat-Template/Tool-Parser in der Serverkonfiguration prüfen; der Test wird nicht umgangen. |
| Port 11435 belegt | Die App wählt automatisch den nächsten freien Port und zeigt ihn an. Snippets verwenden den tatsächlichen Port. |
| SmartScreen-Warnung | Installer ist nicht signiert; Checksumme prüfen und nur vertrauenswürdige Artefakte verwenden. |

## Lizenzen und Attribution

- Modell-Dateien und Modellkarte: [`pengsonal/DeepSeek-V4-All-Devices-GGUF`](https://huggingface.co/pengsonal/DeepSeek-V4-All-Devices-GGUF);
  die Modellkarte nennt eine gemischte Lizenz (`mixed-mit-apache-2.0`) mit Quellen-/Lizenzangaben.
- llama.cpp: MIT-Lizenz (Release `b13368`).
- cloudflared: Apache-2.0.
- ngrok: proprietäre Software, Nutzung unterliegt den ngrok-Bedingungen; eigener Token erforderlich.
- PySide6/Qt, Starlette, Uvicorn, httpx, keyring, pydantic: jeweilige Open-Source-Lizenzen.
