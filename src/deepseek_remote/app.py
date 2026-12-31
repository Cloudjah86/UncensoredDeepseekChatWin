"""Application entry point for the Windows desktop relay."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from deepseek_remote import DISPLAY_NAME, VERSION
from deepseek_remote.core.config_store import ConfigStore, local_app_data_dir, logs_dir
from deepseek_remote.core.local_relay import LocalRelayServer

logger = logging.getLogger("deepseek_remote.app")


def configure_logging() -> None:
    try:
        target_dir = logs_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            target_dir / "app.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError:
        handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(getattr(existing, "_deepseek_handler", False) for existing in root.handlers):
        setattr(handler, "_deepseek_handler", True)
        root.addHandler(handler)
    for noisy in ("httpx", "httpcore", "uvicorn.access", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    try:
        from PySide6.QtCore import QLockFile
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError as exc:
        print(f"PySide6 ist nicht installiert: {exc}", file=sys.stderr)
        return 1

    from deepseek_remote.ui.main_window import MainWindow

    app = QApplication(sys.argv if argv is None else argv)
    app.setApplicationName(DISPLAY_NAME)
    app.setApplicationDisplayName(DISPLAY_NAME)
    app.setOrganizationName("Cloudjah86")
    app.setApplicationVersion(VERSION)

    lock_dir = local_app_data_dir()
    try:
        lock_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    lock = QLockFile(str(lock_dir / "app.lock"))
    if not lock.tryLock(100):
        QMessageBox.information(
            None,
            DISPLAY_NAME,
            "Die Anwendung läuft bereits. Bitte das geöffnete Fenster verwenden.",
        )
        return 0

    store = ConfigStore()
    relay = LocalRelayServer()
    window = MainWindow(store, relay)
    app.aboutToQuit.connect(window.shutdown)
    window.show()
    logger.info("Anwendung gestartet (Version %s).", VERSION)
    try:
        return app.exec()
    finally:
        try:
            window.shutdown()
        except Exception:
            pass
        lock.unlock()
        logger.info("Anwendung beendet.")


if __name__ == "__main__":
    raise SystemExit(main())
