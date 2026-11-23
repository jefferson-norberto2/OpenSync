"""Cross-platform PySide6 desktop GUI for OpenCode Ollama Sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from PySide6 import QtCore, QtGui, QtWidgets

from opencode_ollama_sync.sync import (
    OllamaHost,
    SyncResult,
    get_default_config_path,
    get_hosts_file_path,
    inspect_config_providers,
    load_hosts,
    save_hosts,
    sync_ollama_hosts,
)

_REMOVE_BUTTON_WIDTH = 84

_APP_STYLESHEET = """
QGroupBox {
    border: 1px solid rgba(128, 128, 128, 0.30);
    border-radius: 6px;
    margin-top: 10px;
    padding: 12px 10px 10px 10px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 5px;
}
QLabel#columnHeader {
    font-weight: 600;
}
QWidget#rowsContainer {
    background: transparent;
}
QLineEdit, QPlainTextEdit {
    border: 1px solid rgba(128, 128, 128, 0.35);
    border-radius: 5px;
    padding: 5px 8px;
}
QLineEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #2563eb;
}
QPushButton {
    border: 1px solid rgba(128, 128, 128, 0.35);
    border-radius: 5px;
    padding: 6px 12px;
}
QPushButton:hover {
    border-color: rgba(128, 128, 128, 0.65);
}
QPushButton#primaryButton {
    background-color: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 9px 16px;
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: #1d4ed8;
}
QPushButton#primaryButton:pressed {
    background-color: #1e40af;
}
QPushButton#primaryButton:disabled {
    background-color: rgba(37, 99, 235, 0.45);
    color: rgba(255, 255, 255, 0.78);
}
"""


@dataclass
class _ServerRow:
    """UI widgets for a single Ollama server entry row."""

    container: QtWidgets.QWidget
    url_edit: QtWidgets.QLineEdit
    label_edit: QtWidgets.QLineEdit
    remove_button: QtWidgets.QPushButton

    def to_host(self) -> OllamaHost:
        """Convert row field values into a trimmed OllamaHost instance."""
        return OllamaHost(
            label=self.label_edit.text().strip(),
            url=self.url_edit.text().strip(),
        )


class _SyncWorker(QtCore.QObject):
    """Background worker that runs sync_ollama_hosts off the Qt GUI thread."""

    finished = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, hosts: list[OllamaHost], config_path: Path) -> None:
        super().__init__()
        self._hosts = hosts
        self._config_path = config_path

    @QtCore.Slot()
    def run(self) -> None:
        """Execute network discovery and configuration update."""
        try:
            summary = sync_ollama_hosts(self._hosts, config_path=self._config_path)
        except Exception as exc:  # noqa: BLE001 - report unexpected failures via signal
            self.failed.emit(str(exc))
            return
        self.finished.emit(summary)


class OllamaSyncApp(QtWidgets.QMainWindow):
    """Main PySide6 window for syncing Ollama server models into OpenCode."""

    def __init__(
        self,
        *,
        config_path: Path | None = None,
        hosts_path: Path | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._hosts_path = hosts_path or get_hosts_file_path()
        self._rows: list[_ServerRow] = []
        self._is_syncing = False
        self._sync_thread: QtCore.QThread | None = None
        self._sync_worker: _SyncWorker | None = None

        self._configure_window()
        self._build_ui(default_config_path=config_path or get_default_config_path())
        self._load_initial_hosts()

    def _configure_window(self) -> None:
        """Configure window metadata, sizing, and cross-platform QSS."""
        self.setWindowTitle("OpenCode Ollama Sync")
        self.resize(800, 580)
        self.setMinimumSize(680, 480)
        self.setStyleSheet(_APP_STYLESHEET)

    def _build_ui(self, *, default_config_path: Path) -> None:
        """Construct all window sections and responsive layouts."""
        central = QtWidgets.QWidget(self)
        self.setCentralWidget(central)

        root_layout = QtWidgets.QVBoxLayout(central)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)

        root_layout.addWidget(self._build_target_section(default_config_path))
        root_layout.addWidget(self._build_servers_section(), stretch=2)

        self._sync_button = QtWidgets.QPushButton("Sync Models")
        self._sync_button.setObjectName("primaryButton")
        self._sync_button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self._sync_button.clicked.connect(self._on_sync_clicked)
        root_layout.addWidget(self._sync_button)

        root_layout.addWidget(self._build_log_section(), stretch=3)

    def _build_target_section(self, default_config_path: Path) -> QtWidgets.QGroupBox:
        """Build the target opencode.jsonc path input and Browse button."""
        group = QtWidgets.QGroupBox("Target opencode.jsonc")
        layout = QtWidgets.QHBoxLayout(group)
        layout.setSpacing(8)

        self.config_path_edit = QtWidgets.QLineEdit(str(default_config_path))
        self.config_path_edit.setPlaceholderText("Path to opencode.jsonc")
        layout.addWidget(self.config_path_edit, stretch=1)

        browse_button = QtWidgets.QPushButton("Browse...")
        browse_button.clicked.connect(self._on_browse_clicked)
        layout.addWidget(browse_button)

        self._load_button = QtWidgets.QPushButton("Load")
        self._load_button.clicked.connect(self._on_load_clicked)
        layout.addWidget(self._load_button)

        return group

    def _build_servers_section(self) -> QtWidgets.QGroupBox:
        """Build the column headers, scrollable server rows, and Add Server button."""
        group = QtWidgets.QGroupBox("Ollama Servers")
        group_layout = QtWidgets.QVBoxLayout(group)
        group_layout.setSpacing(8)

        headers_layout = QtWidgets.QHBoxLayout()
        headers_layout.setContentsMargins(0, 0, 4, 0)
        headers_layout.setSpacing(8)

        header_specs = (
            ("IP or URL (default port 11434)", 4),
            ("Label", 2),
        )
        for text, stretch in header_specs:
            label = QtWidgets.QLabel(text)
            label.setObjectName("columnHeader")
            headers_layout.addWidget(label, stretch=stretch)

        headers_layout.addSpacing(_REMOVE_BUTTON_WIDTH)
        group_layout.addLayout(headers_layout)

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        rows_container = QtWidgets.QWidget()
        rows_container.setObjectName("rowsContainer")
        self._rows_layout = QtWidgets.QVBoxLayout(rows_container)
        self._rows_layout.setContentsMargins(0, 0, 4, 0)
        self._rows_layout.setSpacing(6)
        self._rows_layout.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)

        scroll_area.setWidget(rows_container)
        group_layout.addWidget(scroll_area, stretch=1)

        controls_layout = QtWidgets.QHBoxLayout()
        add_button = QtWidgets.QPushButton("+ Add Server")
        add_button.clicked.connect(lambda: self._add_row())
        controls_layout.addWidget(add_button)
        controls_layout.addStretch(1)
        group_layout.addLayout(controls_layout)

        return group

    def _build_log_section(self) -> QtWidgets.QGroupBox:
        """Build the read-only monospace output log section."""
        group = QtWidgets.QGroupBox("Output")
        layout = QtWidgets.QVBoxLayout(group)

        self._log_edit = QtWidgets.QPlainTextEdit()
        self._log_edit.setReadOnly(True)
        fixed_font = QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont
        )
        self._log_edit.setFont(fixed_font)
        layout.addWidget(self._log_edit)

        return group

    def _load_initial_hosts(self) -> None:
        """Populate rows from saved hosts or start with one blank row."""
        saved_hosts = load_hosts(self._hosts_path)
        if saved_hosts:
            for host in saved_hosts:
                self._add_row(host)
        else:
            self._add_row()

    def _add_row(self, host: OllamaHost | None = None) -> None:
        """Append an editable server row to the servers list."""
        row_widget = QtWidgets.QWidget()
        row_layout = QtWidgets.QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(8)

        url_edit = QtWidgets.QLineEdit(host.url if host else "")
        url_edit.setPlaceholderText("e.g., 192.168.155.46")

        label_edit = QtWidgets.QLineEdit(host.label if host else "")
        label_edit.setPlaceholderText("e.g., Jetson")

        remove_button = QtWidgets.QPushButton("Remove")
        remove_button.setFixedWidth(_REMOVE_BUTTON_WIDTH)

        row_layout.addWidget(url_edit, stretch=4)
        row_layout.addWidget(label_edit, stretch=2)
        row_layout.addWidget(remove_button)

        row_obj = _ServerRow(
            container=row_widget,
            url_edit=url_edit,
            label_edit=label_edit,
            remove_button=remove_button,
        )
        remove_button.clicked.connect(lambda _checked=False, r=row_obj: self._remove_row(r))

        self._rows.append(row_obj)
        self._rows_layout.addWidget(row_widget)

    def _remove_row(self, row_obj: _ServerRow) -> None:
        """Remove a server row from the list and schedule widget cleanup."""
        if row_obj not in self._rows:
            return
        self._rows.remove(row_obj)
        self._rows_layout.removeWidget(row_obj.container)
        row_obj.container.deleteLater()

    def _clear_rows(self) -> None:
        """Remove all existing server rows from the list."""
        for row_obj in self._rows:
            self._rows_layout.removeWidget(row_obj.container)
            row_obj.container.deleteLater()
        self._rows.clear()

    def _on_browse_clicked(self) -> None:
        """Open a file dialog to choose the target opencode.jsonc path."""
        current_raw = self.config_path_edit.text().strip()
        current_path = (
            Path(current_raw).expanduser() if current_raw else get_default_config_path()
        )
        initial_target = (
            str(current_path)
            if current_path.parent.exists()
            else str(Path.home() / (current_path.name or "opencode.jsonc"))
        )

        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Select OpenCode Configuration File",
            initial_target,
            "JSONC Files (*.jsonc);;JSON Files (*.json);;All Files (*)",
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
        )
        if selected:
            self.config_path_edit.setText(selected)

    def _on_load_clicked(self) -> None:
        """Load configured Ollama providers from the target opencode.jsonc file."""
        if self._is_syncing:
            return

        raw_path = self.config_path_edit.text().strip()
        if not raw_path:
            QtWidgets.QMessageBox.warning(
                self,
                "File Not Found",
                "The configuration file does not exist:\n",
            )
            self._append_log("[WARN] Target configuration path cannot be empty.", "warn")
            return

        config_path = Path(raw_path).expanduser()
        if not config_path.exists():
            QtWidgets.QMessageBox.warning(
                self,
                "File Not Found",
                f"The configuration file does not exist:\n{config_path}",
            )
            self._append_log(
                f"[WARN] The configuration file does not exist: {config_path}",
                "warn",
            )
            return

        try:
            providers = inspect_config_providers(config_path)
        except Exception as exc:  # noqa: BLE001 - surface exact cause in dialog and log
            error_detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            QtWidgets.QMessageBox.warning(
                self,
                "Invalid Configuration",
                f"Could not read configuration file:\n{error_detail}",
            )
            self._append_log(
                f"[WARN] Could not read configuration file {config_path}: {error_detail}",
                "warn",
            )
            return

        if not providers:
            QtWidgets.QMessageBox.warning(
                self,
                "No Servers Configured",
                f"No Ollama servers were found in:\n{config_path}",
            )
            self._append_log(
                f"[WARN] No Ollama servers were found in: {config_path}",
                "warn",
            )
            return

        self._clear_rows()
        for provider in providers:
            self._add_row(OllamaHost(label=provider.label, url=provider.url))

        self._append_log(f"Loaded {len(providers)} server(s) from: {config_path}")
        for provider in providers:
            models_summary = ", ".join(provider.models) if provider.models else "none"
            self._append_log(
                f"[OK] {provider.label} ({provider.url or 'no URL'}) -> "
                f"{provider.provider_id} ({len(provider.models)} model(s): {models_summary})",
                "ok",
            )

    def _append_log(self, message: str, level: str = "info") -> None:
        """Append a styled line to the read-only output log and scroll to bottom."""
        cursor = self._log_edit.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        if not self._log_edit.document().isEmpty():
            cursor.insertText("\n", QtGui.QTextCharFormat())

        text_format = QtGui.QTextCharFormat()
        if level == "ok":
            text_format.setForeground(QtGui.QColor("#15803d"))
        elif level == "warn":
            text_format.setForeground(QtGui.QColor("#b45309"))

        cursor.insertText(message, text_format)
        scrollbar = self._log_edit.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _collect_hosts(self) -> list[OllamaHost]:
        """Collect non-blank host entries from the server rows."""
        hosts: list[OllamaHost] = []
        for row in self._rows:
            host = row.to_host()
            if host.url or host.label:
                hosts.append(host)
        return hosts

    def _on_sync_clicked(self) -> None:
        """Persist current host rows and run model sync in a background QThread."""
        if self._is_syncing:
            return

        target_raw = self.config_path_edit.text().strip()
        if not target_raw:
            self._append_log("[WARN] Target configuration path cannot be empty.", "warn")
            return
        target_path = Path(target_raw).expanduser()

        hosts = self._collect_hosts()
        try:
            save_hosts(hosts, self._hosts_path)
        except OSError as exc:
            self._append_log(
                f"[WARN] Could not save host list to {self._hosts_path}: {exc}",
                "warn",
            )

        if not hosts:
            self._append_log(
                "[WARN] Please add at least one Ollama server before syncing.",
                "warn",
            )
            return

        self._is_syncing = True
        self._sync_button.setEnabled(False)
        self._sync_button.setText("Syncing...")
        self._load_button.setEnabled(False)
        self._append_log(f"Syncing models from {len(hosts)} server(s)...")

        thread = QtCore.QThread(self)
        worker = _SyncWorker(hosts, target_path)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_sync_succeeded)
        worker.failed.connect(self._on_sync_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_worker_refs)

        self._sync_thread = thread
        self._sync_worker = worker
        thread.start()

    @QtCore.Slot(object)
    def _on_sync_succeeded(self, summary: SyncResult) -> None:
        """Display per-host sync results and re-enable the Sync Models button."""
        self._is_syncing = False
        self._sync_button.setEnabled(True)
        self._sync_button.setText("Sync Models")
        self._load_button.setEnabled(True)

        for result in summary.results:
            if result.ok:
                self._append_log(
                    f"[OK] {result.label} ({result.url}) -> {result.provider_id}: "
                    f"{result.message}",
                    "ok",
                )
            else:
                self._append_log(
                    f"[WARN] {result.label} ({result.url or 'no URL'}): {result.message}",
                    "warn",
                )

        if summary.updated:
            self._append_log(f"Saved configuration to: {summary.config_path}")
        else:
            self._append_log(
                "[WARN] No servers responded successfully; configuration file was not modified.",
                "warn",
            )

    @QtCore.Slot(str)
    def _on_sync_failed(self, error_message: str) -> None:
        """Display unexpected sync failure and re-enable the Sync Models button."""
        self._is_syncing = False
        self._sync_button.setEnabled(True)
        self._sync_button.setText("Sync Models")
        self._load_button.setEnabled(True)
        self._append_log(f"[WARN] Synchronization failed: {error_message}", "warn")

    @QtCore.Slot()
    def _clear_worker_refs(self) -> None:
        """Clear QThread/worker references once the thread has exited."""
        self._sync_worker = None
        self._sync_thread = None

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        """Wait briefly for any active sync thread before closing the window."""
        if self._sync_thread is not None and self._sync_thread.isRunning():
            self._sync_thread.quit()
            self._sync_thread.wait(2000)
        super().closeEvent(event)


def main() -> None:
    """Launch the OpenCode Ollama Sync PySide6 desktop application."""
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("OpenCode Ollama Sync")
    app.setOrganizationName("OpenCode")

    window = OllamaSyncApp()
    window.show()
    sys.exit(app.exec())
