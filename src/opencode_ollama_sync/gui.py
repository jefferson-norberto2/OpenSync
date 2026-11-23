"""Cross-platform Tkinter desktop GUI for OpenCode Ollama Sync."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import tkinter as tk
from tkinter import filedialog, ttk

from opencode_ollama_sync.sync import (
    OllamaHost,
    SyncResult,
    get_default_config_path,
    get_hosts_file_path,
    load_hosts,
    save_hosts,
    sync_ollama_hosts,
)


@dataclass
class _ServerRow:
    """UI widgets and StringVars for a single Ollama server entry row."""

    label_var: tk.StringVar
    url_var: tk.StringVar
    provider_id_var: tk.StringVar
    label_entry: ttk.Entry
    url_entry: ttk.Entry
    provider_id_entry: ttk.Entry
    remove_button: ttk.Button

    def widgets(self) -> tuple[tk.Widget, ...]:
        """Return all widgets owned by this row."""
        return (
            self.label_entry,
            self.url_entry,
            self.provider_id_entry,
            self.remove_button,
        )

    def to_host(self) -> OllamaHost:
        """Convert row field values into a trimmed OllamaHost instance."""
        return OllamaHost(
            label=self.label_var.get().strip(),
            url=self.url_var.get().strip(),
            provider_id=self.provider_id_var.get().strip(),
        )


class OllamaSyncApp:
    """Main Tkinter application window for syncing Ollama models to OpenCode."""

    def __init__(
        self,
        root: tk.Tk,
        *,
        config_path: Path | None = None,
        hosts_path: Path | None = None,
    ) -> None:
        self.root = root
        self._hosts_path = hosts_path or get_hosts_file_path()
        self._rows: list[_ServerRow] = []
        self._is_syncing = False

        self._configure_window()
        self._build_ui(default_config_path=config_path or get_default_config_path())
        self._load_initial_hosts()

    def _configure_window(self) -> None:
        """Set window title, size constraints, and cross-platform ttk theme."""
        self.root.title("OpenCode Ollama Sync")
        self.root.geometry("780x560")
        self.root.minsize(680, 460)
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        style = ttk.Style(self.root)
        if sys.platform.startswith("linux") and "clam" in style.theme_names():
            style.theme_use("clam")

    def _build_ui(self, *, default_config_path: Path) -> None:
        """Construct all GUI sections and bind responsive grid layouts."""
        container = ttk.Frame(self.root, padding=12)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=2)
        container.rowconfigure(3, weight=3)

        self._build_target_section(container, default_config_path)
        self._build_servers_section(container)
        self._build_sync_button(container)
        self._build_log_section(container)

    def _build_target_section(
        self, parent: ttk.Frame, default_config_path: Path
    ) -> None:
        """Build the target opencode.jsonc file path input and Browse button."""
        target_frame = ttk.LabelFrame(parent, text="Target File", padding=10)
        target_frame.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        target_frame.columnconfigure(0, weight=1)

        self.config_path_var = tk.StringVar(value=str(default_config_path))
        self._config_entry = ttk.Entry(target_frame, textvariable=self.config_path_var)
        self._config_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        browse_button = ttk.Button(
            target_frame,
            text="Browse...",
            command=self._on_browse_clicked,
        )
        browse_button.grid(row=0, column=1, sticky="e")

    def _build_servers_section(self, parent: ttk.Frame) -> None:
        """Build the scrollable Ollama server table and Add Server button."""
        servers_frame = ttk.LabelFrame(parent, text="Ollama Servers", padding=10)
        servers_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        servers_frame.columnconfigure(0, weight=1)
        servers_frame.rowconfigure(0, weight=1)

        list_container = ttk.Frame(servers_frame)
        list_container.grid(row=0, column=0, sticky="nsew")
        list_container.columnconfigure(0, weight=1)
        list_container.rowconfigure(0, weight=1)

        self._servers_canvas = tk.Canvas(
            list_container,
            highlightthickness=0,
            borderwidth=0,
            height=150,
        )
        self._servers_canvas.grid(row=0, column=0, sticky="nsew")

        servers_scrollbar = ttk.Scrollbar(
            list_container,
            orient="vertical",
            command=self._servers_canvas.yview,
        )
        servers_scrollbar.grid(row=0, column=1, sticky="ns")
        self._servers_canvas.configure(yscrollcommand=servers_scrollbar.set)

        self._rows_frame = ttk.Frame(self._servers_canvas)
        self._rows_frame.columnconfigure(0, weight=2, minsize=120)
        self._rows_frame.columnconfigure(1, weight=4, minsize=220)
        self._rows_frame.columnconfigure(2, weight=2, minsize=140)
        self._rows_frame.columnconfigure(3, weight=0)

        self._canvas_window_id = self._servers_canvas.create_window(
            (0, 0),
            window=self._rows_frame,
            anchor="nw",
        )
        self._rows_frame.bind("<Configure>", self._on_rows_frame_configure)
        self._servers_canvas.bind("<Configure>", self._on_canvas_configure)
        self._servers_canvas.bind("<Enter>", self._bind_mousewheel)
        self._servers_canvas.bind("<Leave>", self._unbind_mousewheel)

        headers = (
            "Label",
            "IP or URL (default port 11434)",
            "Provider ID (optional)",
            "",
        )
        for col_idx, header_text in enumerate(headers):
            header_label = ttk.Label(
                self._rows_frame,
                text=header_text,
                font=("TkDefaultFont", 9, "bold"),
            )
            header_label.grid(
                row=0,
                column=col_idx,
                sticky="w",
                padx=(0, 8) if col_idx < 3 else (0, 0),
                pady=(0, 6),
            )

        controls_frame = ttk.Frame(servers_frame)
        controls_frame.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        add_button = ttk.Button(
            controls_frame,
            text="+ Add Server",
            command=lambda: self._add_row(),
        )
        add_button.pack(side="left")

    def _build_sync_button(self, parent: ttk.Frame) -> None:
        """Build the full-width Sync Models action button."""
        self._sync_button = ttk.Button(
            parent,
            text="Sync Models",
            command=self._on_sync_clicked,
        )
        self._sync_button.grid(row=2, column=0, sticky="ew", pady=(0, 10))

    def _build_log_section(self, parent: ttk.Frame) -> None:
        """Build the read-only scrollable output log area."""
        log_frame = ttk.LabelFrame(parent, text="Output Log", padding=10)
        log_frame.grid(row=3, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self._log_text = tk.Text(
            log_frame,
            height=10,
            wrap="word",
            state="disabled",
            font=("TkFixedFont", 9),
        )
        self._log_text.grid(row=0, column=0, sticky="nsew")

        log_scrollbar = ttk.Scrollbar(
            log_frame,
            orient="vertical",
            command=self._log_text.yview,
        )
        log_scrollbar.grid(row=0, column=1, sticky="ns")
        self._log_text.configure(yscrollcommand=log_scrollbar.set)

        self._log_text.tag_configure("ok", foreground="#1b7f3b")
        self._log_text.tag_configure("warn", foreground="#b45309")
        self._log_text.tag_configure("info", foreground="#1f2937")

    def _on_rows_frame_configure(self, _event: tk.Event[tk.Misc]) -> None:
        """Update the scrollable region whenever server rows are added or removed."""
        self._servers_canvas.configure(scrollregion=self._servers_canvas.bbox("all"))

    def _on_canvas_configure(self, event: tk.Event[tk.Misc]) -> None:
        """Keep the inner server table frame matched to the canvas width."""
        self._servers_canvas.itemconfigure(self._canvas_window_id, width=event.width)

    def _bind_mousewheel(self, _event: tk.Event[tk.Misc]) -> None:
        """Enable mousewheel scrolling while the cursor hovers over the server list."""
        self._servers_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self._servers_canvas.bind_all("<Button-4>", self._on_mousewheel_linux)
        self._servers_canvas.bind_all("<Button-5>", self._on_mousewheel_linux)

    def _unbind_mousewheel(self, _event: tk.Event[tk.Misc]) -> None:
        """Restore default scrolling when the cursor leaves the server list."""
        self._servers_canvas.unbind_all("<MouseWheel>")
        self._servers_canvas.unbind_all("<Button-4>")
        self._servers_canvas.unbind_all("<Button-5>")

    def _on_mousewheel(self, event: tk.Event[tk.Misc]) -> None:
        """Scroll server rows vertically on Windows/macOS."""
        delta = int(-1 * (event.delta / 120)) if event.delta else 0
        if delta:
            self._servers_canvas.yview_scroll(delta, "units")

    def _on_mousewheel_linux(self, event: tk.Event[tk.Misc]) -> None:
        """Scroll server rows vertically on X11/Linux."""
        if event.num == 4:
            self._servers_canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self._servers_canvas.yview_scroll(1, "units")

    def _load_initial_hosts(self) -> None:
        """Populate server rows from disk or initialize a single blank row."""
        saved_hosts = load_hosts(self._hosts_path)
        if saved_hosts:
            for host in saved_hosts:
                self._add_row(host)
        else:
            self._add_row()

    def _add_row(self, host: OllamaHost | None = None) -> None:
        """Append an editable server row to the servers table."""
        label_var = tk.StringVar(value=host.label if host else "")
        url_var = tk.StringVar(value=host.url if host else "")
        provider_id_var = tk.StringVar(value=host.provider_id if host else "")

        label_entry = ttk.Entry(self._rows_frame, textvariable=label_var)
        url_entry = ttk.Entry(self._rows_frame, textvariable=url_var)
        provider_id_entry = ttk.Entry(self._rows_frame, textvariable=provider_id_var)

        row_obj = _ServerRow(
            label_var=label_var,
            url_var=url_var,
            provider_id_var=provider_id_var,
            label_entry=label_entry,
            url_entry=url_entry,
            provider_id_entry=provider_id_entry,
            remove_button=ttk.Button(self._rows_frame, text="Remove"),
        )
        row_obj.remove_button.configure(command=lambda r=row_obj: self._remove_row(r))

        self._rows.append(row_obj)
        self._grid_row(row_obj, row_index=len(self._rows))

    def _grid_row(self, row_obj: _ServerRow, *, row_index: int) -> None:
        """Place a server row's widgets at the specified grid row index."""
        row_obj.label_entry.grid(
            row=row_index, column=0, sticky="ew", padx=(0, 8), pady=3
        )
        row_obj.url_entry.grid(
            row=row_index, column=1, sticky="ew", padx=(0, 8), pady=3
        )
        row_obj.provider_id_entry.grid(
            row=row_index, column=2, sticky="ew", padx=(0, 8), pady=3
        )
        row_obj.remove_button.grid(row=row_index, column=3, sticky="e", pady=3)

    def _remove_row(self, row_obj: _ServerRow) -> None:
        """Remove the specified server row and re-pack remaining rows cleanly."""
        if row_obj not in self._rows:
            return
        for widget in row_obj.widgets():
            widget.destroy()
        self._rows.remove(row_obj)

        for idx, remaining_row in enumerate(self._rows, start=1):
            self._grid_row(remaining_row, row_index=idx)

    def _on_browse_clicked(self) -> None:
        """Open a file chooser dialog to select the target opencode.jsonc file."""
        current_raw = self.config_path_var.get().strip()
        current_path = (
            Path(current_raw).expanduser() if current_raw else get_default_config_path()
        )
        initial_dir = (
            str(current_path.parent) if current_path.parent.exists() else str(Path.home())
        )
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            title="Select OpenCode Configuration File",
            initialdir=initial_dir,
            initialfile=current_path.name or "opencode.jsonc",
            defaultextension=".jsonc",
            confirmoverwrite=False,
            filetypes=[
                ("JSONC files", "*.jsonc"),
                ("JSON files", "*.json"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self.config_path_var.set(selected)

    def _append_log(self, message: str, tag: str = "info") -> None:
        """Append a line to the read-only output log widget and scroll to bottom."""
        self._log_text.configure(state="normal")
        self._log_text.insert("end", message + "\n", tag)
        self._log_text.see("end")
        self._log_text.configure(state="disabled")

    def _collect_hosts(self) -> list[OllamaHost]:
        """Collect non-blank server rows from the UI."""
        hosts: list[OllamaHost] = []
        for row in self._rows:
            host = row.to_host()
            if host.label or host.url or host.provider_id:
                hosts.append(host)
        return hosts

    def _on_sync_clicked(self) -> None:
        """Persist host rows and launch background model synchronization."""
        if self._is_syncing:
            return

        target_raw = self.config_path_var.get().strip()
        if not target_raw:
            self._append_log("[WARN] Target configuration path cannot be empty.", tag="warn")
            return
        target_path = Path(target_raw).expanduser()

        hosts = self._collect_hosts()
        try:
            save_hosts(hosts, self._hosts_path)
        except OSError as exc:
            self._append_log(
                f"[WARN] Could not save host list to {self._hosts_path}: {exc}",
                tag="warn",
            )

        if not hosts:
            self._append_log(
                "[WARN] Please add at least one Ollama server before syncing.",
                tag="warn",
            )
            return

        self._is_syncing = True
        self._sync_button.configure(state="disabled", text="Syncing...")
        self._append_log(f"Syncing models from {len(hosts)} server(s)...", tag="info")

        worker = threading.Thread(
            target=self._run_sync_worker,
            args=(hosts, target_path),
            daemon=True,
        )
        worker.start()

    def _run_sync_worker(self, hosts: list[OllamaHost], target_path: Path) -> None:
        """Execute network sync in a background daemon thread."""
        summary: SyncResult | None = None
        error: Exception | None = None
        try:
            summary = sync_ollama_hosts(hosts, config_path=target_path)
        except Exception as exc:  # noqa: BLE001 - marshal unexpected failures to UI thread
            error = exc

        try:
            self.root.after(0, self._on_sync_complete, summary, error)
        except tk.TclError:
            pass

    def _on_sync_complete(
        self, summary: SyncResult | None, error: Exception | None
    ) -> None:
        """Render sync results in the log and re-enable the Sync Models button."""
        self._is_syncing = False
        self._sync_button.configure(state="normal", text="Sync Models")

        if error is not None:
            self._append_log(f"[WARN] Synchronization failed: {error}", tag="warn")
            return

        if summary is None:
            return

        for result in summary.results:
            if result.ok:
                self._append_log(
                    f"[OK] {result.label} ({result.url}) -> {result.provider_id}: "
                    f"{result.message}",
                    tag="ok",
                )
            else:
                self._append_log(
                    f"[WARN] {result.label} ({result.url or 'no URL'}): {result.message}",
                    tag="warn",
                )

        if summary.updated:
            self._append_log(f"Saved configuration to: {summary.config_path}", tag="info")
        else:
            self._append_log(
                "[WARN] No servers responded successfully; configuration file was not modified.",
                tag="warn",
            )


def main() -> None:
    """Launch the OpenCode Ollama Sync desktop application."""
    root = tk.Tk()
    OllamaSyncApp(root)
    root.mainloop()
