"""Main window for the German four-step workflow."""

from __future__ import annotations

import logging
import threading
from functools import partial

from PySide6.QtCore import QObject, QTimer, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from deepseek_remote import DISPLAY_NAME, VERSION
from deepseek_remote.core.client_snippets import build_snippets, local_base_url
from deepseek_remote.core.config_store import AppConfig, ConfigStore, ConfigStoreError
from deepseek_remote.core.connection_code import (
    ConnectionCode,
    ConnectionCodeError,
    mask_secret,
    parse_connection_code,
)
from deepseek_remote.core.health import (
    HEALTH_POLL_INTERVAL,
    HealthResult,
    check_health,
    next_poll_delay,
)
from deepseek_remote.core.local_relay import LocalRelayServer, RelayConfig

logger = logging.getLogger("deepseek_remote.ui")

REPO_BASE_URL = "https://github.com/Cloudjah86/UncensoredDeepseekChatWin"
NOTEBOOK_GITHUB_URL = (
    f"{REPO_BASE_URL}/blob/main/notebooks/DeepSeek_Backend.ipynb"
)
NOTEBOOK_COLAB_URL = (
    "https://colab.research.google.com/github/Cloudjah86/UncensoredDeepseekChatWin/"
    "blob/main/notebooks/DeepSeek_Backend.ipynb"
)

STATUS_COLORS = {
    "connected": "#1f7a3a",
    "offline": "#b3261e",
    "neutral": "#5f6368",
    "warning": "#8a5a00",
}

WARNING_TEXT = (
    "Hinweis: Free-Tier-Sitzungen (Colab/Kaggle) sind zeitlich begrenzt und nicht garantiert "
    "verfügbar. Code und Prompts laufen über einen Drittanbieter-Tunnel (Cloudflare bzw. ngrok). "
    "Das Backend nutzt ein 4B-/9B-Distillat, nicht das vollständige DeepSeek V4, und liefert keine "
    "garantierte Coding-Qualität. Uncensored-Ausgaben können falschen oder schädlichen Code "
    "enthalten und müssen geprüft werden."
)


class _HealthSignals(QObject):
    finished = Signal(object)


class MainWindow(QMainWindow):
    def __init__(self, store: ConfigStore, relay: LocalRelayServer) -> None:
        super().__init__()
        self._store = store
        self._relay = relay
        self._config: AppConfig = store.load()
        self._remote_key: str | None = None
        self._current_code: ConnectionCode | None = None
        self._health_failures = 0
        self._health_in_flight = False
        self._health_timer = QTimer(self)
        self._health_timer.setSingleShot(True)
        self._health_timer.timeout.connect(self._start_health_check)
        self._health_signals = _HealthSignals(self)
        self._health_signals.finished.connect(self._on_health_result)
        self._closing = False
        self._last_state_key = ""

        self.setWindowTitle(f"{DISPLAY_NAME} {VERSION}")
        self.resize(1000, 900)
        self._build_ui()
        self._refresh_snippets()
        self._apply_stored_configuration()

    def _build_ui(self) -> None:
        outer = QWidget(self)
        outer_layout = QVBoxLayout(outer)
        outer_layout.setContentsMargins(12, 12, 12, 12)
        outer_layout.setSpacing(10)

        warning = QLabel(WARNING_TEXT, outer)
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "QLabel { background-color: #fff4e5; color: #5c3c00; "
            "border: 1px solid #e0b45c; border-radius: 6px; padding: 8px; }"
        )
        outer_layout.addWidget(warning)

        outer_layout.addWidget(self._build_step_one())
        outer_layout.addWidget(self._build_step_two())
        outer_layout.addWidget(self._build_step_three())
        outer_layout.addWidget(self._build_step_four())
        outer_layout.addStretch(1)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(outer)
        self.setCentralWidget(scroll)
        self.statusBar().showMessage("Bereit.")

    def _build_step_one(self) -> QGroupBox:
        group = QGroupBox("1. Backend starten", self)
        layout = QVBoxLayout(group)
        info = QLabel(
            "Öffne das Notebook in Google Colab (GPU-Runtime wählen) oder importiere es in Kaggle "
            "(GPU-Accelerator und Internet aktivieren). Führe dort „Run all“ aus. Der Launcher "
            "lädt das Modell, startet llama-server und den Tunnel, prüft den öffentlichen Endpoint "
            "inklusive Tool-Call und gibt danach einen Verbindungscode aus.\n\n"
            "Kaggle-Import: In Kaggle „Import Notebook“ wählen und die GitHub-Notebook-URL "
            "einfügen. Für ngrok den Token als Secret NGROK_AUTHTOKEN hinterlegen.",
            group,
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        buttons = QHBoxLayout()
        colab_button = QPushButton("Notebook in Colab öffnen", group)
        colab_button.clicked.connect(lambda: self._open_url(NOTEBOOK_COLAB_URL))
        github_button = QPushButton("Notebook auf GitHub öffnen (Kaggle-Import)", group)
        github_button.clicked.connect(lambda: self._open_url(NOTEBOOK_GITHUB_URL))
        readme_button = QPushButton("README öffnen", group)
        readme_button.clicked.connect(lambda: self._open_url(f"{REPO_BASE_URL}/blob/main/README.md"))
        buttons.addWidget(colab_button)
        buttons.addWidget(github_button)
        buttons.addWidget(readme_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return group

    def _build_step_two(self) -> QGroupBox:
        group = QGroupBox("2. Verbindungscode einfügen", self)
        layout = QVBoxLayout(group)
        explanation = QLabel(
            "Der Verbindungscode enthält den Remote-Key und wird wie ein Passwort behandelt. "
            "Er wird maskiert eingegeben, der Key anschließend im Windows Credential Manager "
            "gespeichert und nicht in Snippets, Logs oder Konfigurationsdateien geschrieben.",
            group,
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        row = QHBoxLayout()
        self.code_edit = QLineEdit(group)
        self.code_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.code_edit.setPlaceholderText("dsv4://v1... (wird maskiert)")
        self.code_edit.returnPressed.connect(self._accept_code)
        paste_button = QPushButton("Aus Zwischenablage einfügen", group)
        paste_button.clicked.connect(self._paste_code)
        accept_button = QPushButton("Code übernehmen", group)
        accept_button.clicked.connect(self._accept_code)
        row.addWidget(self.code_edit, 1)
        row.addWidget(paste_button)
        row.addWidget(accept_button)
        layout.addLayout(row)

        self.backend_info_label = QLabel(
            "Kein Backend konfiguriert.", group
        )
        self.backend_info_label.setWordWrap(True)
        self.backend_info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.backend_info_label)
        return group

    def _build_step_three(self) -> QGroupBox:
        group = QGroupBox("3. Status prüfen", self)
        layout = QVBoxLayout(group)

        status_row = QHBoxLayout()
        self.status_badge = QLabel("Nicht konfiguriert", group)
        self.status_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_badge.setMinimumWidth(160)
        self.status_detail = QLabel("Bitte zuerst einen gültigen Verbindungscode einfügen.", group)
        self.status_detail.setWordWrap(True)
        status_row.addWidget(self.status_badge)
        status_row.addWidget(self.status_detail, 1)
        layout.addLayout(status_row)

        endpoint_row = QHBoxLayout()
        endpoint_label = QLabel("Lokaler Endpoint:", group)
        self.local_endpoint_edit = QLineEdit(group)
        self.local_endpoint_edit.setReadOnly(True)
        self.local_endpoint_edit.setText(local_base_url(self._config.port))
        copy_endpoint_button = QPushButton("Endpoint kopieren", group)
        copy_endpoint_button.clicked.connect(
            lambda: self._copy_text(self.local_endpoint_edit.text(), "Lokaler Endpoint kopiert.")
        )
        check_button = QPushButton("Jetzt prüfen", group)
        check_button.clicked.connect(self._manual_health_check)
        endpoint_row.addWidget(endpoint_label)
        endpoint_row.addWidget(self.local_endpoint_edit, 1)
        endpoint_row.addWidget(copy_endpoint_button)
        endpoint_row.addWidget(check_button)
        layout.addLayout(endpoint_row)

        self._set_status_badge("neutral")
        return group

    def _build_step_four(self) -> QGroupBox:
        group = QGroupBox("4. Agent konfigurieren", self)
        layout = QVBoxLayout(group)
        note = QLabel(
            "Snippets enthalten nur die lokale Relay-URL und den Platzhalter-Key „local“, "
            "niemals den Remote-Key. Die Agent-Konfiguration wird nicht automatisch geändert; "
            "die Werte bitte selbst übernehmen.",
            group,
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self.snippet_tabs = QTabWidget(group)
        self.snippet_tabs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.snippet_tabs)
        return group

    def _apply_stored_configuration(self) -> None:
        self._config = self._store.load()
        self.local_endpoint_edit.setText(local_base_url(self._config.port))
        if not self._config.url:
            self._update_status(
                "Nicht konfiguriert",
                "Kein Backend konfiguriert. Bitte zuerst einen Verbindungscode einfügen.",
                "neutral",
            )
            self.backend_info_label.setText("Kein Backend konfiguriert.")
            return
        try:
            key = self._store.get_api_key()
        except ConfigStoreError as exc:
            logger.warning("Credential Manager nicht lesbar: %s", exc)
            self._update_status("Offline", str(exc), "offline")
            return
        if not key:
            self._update_status(
                "Offline",
                "Kein Remote-Key gespeichert. Bitte einen neuen Verbindungscode einfügen.",
                "offline",
            )
            return
        self._remote_key = key
        self.backend_info_label.setText(
            f"Backend: {self._config.url} · Modell: {self._config.model} · "
            f"Profil: {self._config.profile or 'unbekannt'} · "
            f"Kontext: {self._config.context} Token · Remote-Key: {mask_secret(key)} "
            "(gespeichert)"
        )
        self._start_or_update_relay()

    def _start_or_update_relay(self) -> bool:
        config = self._config
        if not config.url or not self._remote_key:
            return False
        relay_config = RelayConfig(
            upstream_url=config.url,
            api_key=self._remote_key,
            model=config.model,
        )
        try:
            if self._relay.is_running:
                self._relay.update_config(relay_config)
                port = self._relay.port or config.port
            else:
                self._relay.update_config(relay_config)
                self._relay.preferred_port = config.port
                port = self._relay.start()
        except Exception as exc:
            logger.warning("Relay konnte nicht gestartet werden: %s", type(exc).__name__)
            self._update_status(
                "Offline",
                "Das lokale Relay konnte nicht gestartet werden. Ist der Port belegt?",
                "offline",
            )
            return False
        if port != config.port:
            self._config = config.model_copy(update={"port": port})
            try:
                self._store.save(self._config)
            except ConfigStoreError:
                logger.warning("Port konnte nicht in der Konfiguration gespeichert werden.")
        self.local_endpoint_edit.setText(local_base_url(port))
        self._refresh_snippets()
        logger.info("Lokales Relay aktiv auf Port %s", port)
        self._schedule_health(0.1)
        return True

    def _paste_code(self) -> None:
        clipboard = QApplication.clipboard()
        self.code_edit.setText(clipboard.text().strip())
        self.code_edit.setFocus()

    def _accept_code(self) -> None:
        raw = self.code_edit.text()
        try:
            code = parse_connection_code(raw)
        except ConnectionCodeError as exc:
            logger.info("Ungültiger Verbindungscode abgelehnt.")
            QMessageBox.warning(self, "Verbindungscode ungültig", str(exc))
            return
        try:
            self._config = self._store.save_connection(code)
            self._remote_key = code.api_key_value
            self._current_code = code
        except ConfigStoreError as exc:
            logger.warning("Verbindungscode konnte nicht gespeichert werden: %s", exc)
            QMessageBox.critical(
                self,
                "Speichern fehlgeschlagen",
                f"{exc}\n\nDer Verbindungscode wurde nicht übernommen.",
            )
            return
        self.code_edit.clear()
        self.backend_info_label.setText(
            f"Backend: {code.masked_summary()} · Remote-Key: {mask_secret(code.api_key_value)} "
            "(im Credential Manager gespeichert)"
        )
        logger.info("Verbindungscode übernommen (Profil %s, Kontext %s).", code.profile, code.context)
        if self._start_or_update_relay():
            self.statusBar().showMessage("Verbindungscode übernommen. Verbindung wird geprüft.", 5000)
        else:
            QMessageBox.warning(
                self,
                "Relay nicht gestartet",
                "Der Verbindungscode wurde gespeichert, aber das lokale Relay konnte nicht "
                "gestartet werden.",
            )

    def _refresh_snippets(self) -> None:
        port = self._relay.port if self._relay.is_running and self._relay.port else self._config.port
        self.local_endpoint_edit.setText(local_base_url(port))
        self.snippet_tabs.clear()
        try:
            snippets = build_snippets(
                port, model=self._config.model, context=self._config.context
            )
        except ValueError:
            snippets = []
        for snippet in snippets:
            page = QWidget(self.snippet_tabs)
            page_layout = QVBoxLayout(page)
            description = QLabel(snippet.description, page)
            description.setWordWrap(True)
            editor = QPlainTextEdit(page)
            editor.setReadOnly(True)
            editor.setPlainText(snippet.text)
            editor.setMinimumHeight(150)
            copy_button = QPushButton("Snippet kopieren", page)
            copy_button.clicked.connect(
                partial(self._copy_text, snippet.text, f"{snippet.title}-Snippet kopiert.")
            )
            page_layout.addWidget(description)
            page_layout.addWidget(editor)
            page_layout.addWidget(copy_button, 0, Qt.AlignmentFlag.AlignLeft)
            self.snippet_tabs.addTab(page, snippet.title)

    def _copy_text(self, text: str, message: str) -> None:
        QApplication.clipboard().setText(text)
        self.statusBar().showMessage(message, 4000)

    def _open_url(self, url: str) -> None:
        if not QDesktopServices.openUrl(QUrl(url)):
            self.statusBar().showMessage("Link konnte nicht im Browser geöffnet werden.", 5000)

    def _set_status_badge(self, tone: str) -> None:
        color = STATUS_COLORS.get(tone, STATUS_COLORS["neutral"])
        self.status_badge.setStyleSheet(
            f"QLabel {{ background-color: {color}; color: white; border-radius: 10px; "
            "padding: 4px 10px; font-weight: bold; }"
        )

    def _update_status(self, state: str, detail: str, tone: str) -> None:
        self.status_badge.setText(state)
        self._set_status_badge(tone)
        self.status_detail.setText(detail)
        key = f"{state}|{detail}"
        if key != self._last_state_key:
            self._last_state_key = key
            logger.info("Status: %s", state)

    def _schedule_health(self, delay: float | None = None) -> None:
        if self._closing:
            return
        if delay is None:
            delay = HEALTH_POLL_INTERVAL
        if not self.isVisible() or self.isMinimized():
            return
        self._health_timer.start(max(1, int(delay * 1000)))

    def _manual_health_check(self) -> None:
        self._health_timer.stop()
        if not self._remote_key or not self._config.url:
            self._update_status(
                "Nicht konfiguriert",
                "Kein Backend konfiguriert. Bitte zuerst einen Verbindungscode einfügen.",
                "neutral",
            )
            return
        self._start_health_check()

    def _start_health_check(self) -> None:
        if self._closing or self._health_in_flight:
            return
        if not self._remote_key or not self._config.url or not self._relay.is_running:
            self._schedule_health(next_poll_delay(self._health_failures))
            return
        port = self._relay.port or self._config.port
        base_url = local_base_url(port)
        model = self._config.model
        self._health_in_flight = True

        def worker() -> None:
            result = check_health(base_url, model=model, timeout=5.0)
            try:
                self._health_signals.finished.emit(result)
            except RuntimeError:
                pass

        threading.Thread(target=worker, name="health-check", daemon=True).start()

    def _on_health_result(self, result: object) -> None:
        self._health_in_flight = False
        if self._closing or not isinstance(result, HealthResult):
            return
        if result.connected:
            self._health_failures = 0
            self._update_status("Verbunden", result.message, "connected")
        else:
            self._health_failures += 1
            detail = result.message
            if result.status_code in (502, 503, 504):
                detail = f"{detail} Bitte neues Backend starten und neuen Verbindungscode einfügen."
            self._update_status("Offline", detail, "offline")
        if self._remote_key and self._config.url:
            self._schedule_health(next_poll_delay(self._health_failures))

    def showEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().showEvent(event)
        if self._remote_key and self._config.url:
            self._schedule_health(0.1)

    def hideEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self._health_timer.stop()
        super().hideEvent(event)

    def shutdown(self) -> None:
        self._closing = True
        self._health_timer.stop()
        try:
            self._relay.stop()
        except Exception as exc:
            logger.warning("Relay-Stopp fehlgeschlagen: %s", type(exc).__name__)

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        self.shutdown()
        super().closeEvent(event)
