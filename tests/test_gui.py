"""Headless PySide6 GUI tests for opencode_ollama_sync.gui."""

from __future__ import annotations

import os
from pathlib import Path
import time
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtWidgets  # noqa: E402

from opencode_ollama_sync.gui import OllamaSyncApp  # noqa: E402
from opencode_ollama_sync.sync import (  # noqa: E402
    HostSyncResult,
    OllamaHost,
    SyncResult,
    load_hosts,
    save_hosts,
)


@pytest.fixture(scope="session")
def qapp() -> QtWidgets.QApplication:
    """Provide a shared QApplication instance for offscreen GUI tests."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    assert isinstance(app, QtWidgets.QApplication)
    return app


def _pump_events_until(
    app: QtWidgets.QApplication,
    predicate: object,
    timeout_seconds: float = 2.0,
) -> None:
    """Process Qt events until predicate() returns True or timeout expires."""
    assert callable(predicate)
    deadline = time.monotonic() + timeout_seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for Qt worker completion.")
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


class TestOllamaSyncApp:
    """Tests for OllamaSyncApp widget behavior."""

    def test_starts_with_single_blank_row_when_no_hosts_saved(
        self, qapp: QtWidgets.QApplication, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "opencode.jsonc"
        hosts_path = tmp_path / "ollama_sync_hosts.json"

        window = OllamaSyncApp(config_path=config_path, hosts_path=hosts_path)
        try:
            assert window.config_path_edit.text() == str(config_path)
            assert len(window._rows) == 1
            assert window._collect_hosts() == []
        finally:
            window.close()

    def test_loads_persisted_hosts_and_manages_rows(
        self, qapp: QtWidgets.QApplication, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "opencode.jsonc"
        hosts_path = tmp_path / "ollama_sync_hosts.json"
        save_hosts(
            [
                OllamaHost(label="Desktop", url="192.168.1.10"),
                OllamaHost(label="Jetson", url="192.168.1.20"),
            ],
            hosts_path,
        )

        window = OllamaSyncApp(config_path=config_path, hosts_path=hosts_path)
        try:
            assert window._collect_hosts() == [
                OllamaHost(label="Desktop", url="192.168.1.10"),
                OllamaHost(label="Jetson", url="192.168.1.20"),
            ]

            window._add_row(OllamaHost(label="Lab", url="10.0.0.5"))
            assert len(window._rows) == 3

            window._remove_row(window._rows[0])
            assert window._collect_hosts() == [
                OllamaHost(label="Jetson", url="192.168.1.20"),
                OllamaHost(label="Lab", url="10.0.0.5"),
            ]
        finally:
            window.close()

    def test_load_button_populates_rows_from_existing_config(
        self, qapp: QtWidgets.QApplication, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "opencode.jsonc"
        config_path.write_text(
            """// Existing config
{
    "providers": {
        "ollama1": {
            "name": "Ollama Studio",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": "http://127.0.0.1:11434/v1"},
            "models": {"qwen3:8b": {"name": "qwen3:8b Studio"}}
        }
    }
}
""",
            encoding="utf-8",
        )
        hosts_path = tmp_path / "ollama_sync_hosts.json"

        window = OllamaSyncApp(config_path=config_path, hosts_path=hosts_path)
        try:
            window._load_button.click()
            assert window._collect_hosts() == [
                OllamaHost(label="Studio", url="http://127.0.0.1:11434")
            ]
            log_text = window._log_edit.toPlainText()
            assert "Loaded 1 server(s)" in log_text
            assert "qwen3:8b" in log_text
        finally:
            window.close()

    def test_load_button_warns_when_config_missing(
        self, qapp: QtWidgets.QApplication, tmp_path: Path
    ) -> None:
        missing_path = tmp_path / "missing.jsonc"
        hosts_path = tmp_path / "ollama_sync_hosts.json"

        window = OllamaSyncApp(config_path=missing_path, hosts_path=hosts_path)
        try:
            with patch.object(QtWidgets.QMessageBox, "warning") as mock_warning:
                window._load_button.click()

            mock_warning.assert_called_once()
            assert "does not exist" in window._log_edit.toPlainText()
        finally:
            window.close()

    def test_sync_button_persists_hosts_and_logs_summary(
        self, qapp: QtWidgets.QApplication, tmp_path: Path
    ) -> None:
        config_path = tmp_path / "opencode.jsonc"
        hosts_path = tmp_path / "ollama_sync_hosts.json"

        window = OllamaSyncApp(config_path=config_path, hosts_path=hosts_path)
        try:
            window._rows[0].url_edit.setText("192.168.1.50")
            window._rows[0].label_edit.setText("Home")

            fake_summary = SyncResult(
                results=[
                    HostSyncResult(
                        label="Home",
                        url="http://192.168.1.50:11434",
                        provider_id="ollama1",
                        ok=True,
                        model_count=2,
                        message="Synced 2 model(s).",
                    )
                ],
                config_path=config_path,
                updated=True,
            )

            with patch(
                "opencode_ollama_sync.gui.sync_ollama_hosts",
                return_value=fake_summary,
            ) as mock_sync:
                window._sync_button.click()
                _pump_events_until(qapp, lambda: not window._is_syncing)

            mock_sync.assert_called_once()
            assert load_hosts(hosts_path) == [
                OllamaHost(label="Home", url="192.168.1.50")
            ]
            assert window._sync_button.isEnabled()
            assert window._sync_button.text() == "Sync Models"
            log_text = window._log_edit.toPlainText()
            assert "[OK] Home (http://192.168.1.50:11434) -> ollama1" in log_text
            assert f"Saved configuration to: {config_path}" in log_text
        finally:
            window.close()
