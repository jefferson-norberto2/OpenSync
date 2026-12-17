# OpenCode Ollama Sync

A lightweight, cross-platform (Linux and Windows) desktop application built with Python and PySide6 that discovers models from one or more Ollama servers on your local network and updates your OpenCode configuration file (`opencode.jsonc`).

## Features

- Native cross-platform desktop interface powered by PySide6 (`pyside6-essentials`) with Python standard library networking and JSONC parsing.
- Normalizes host addresses automatically (e.g. `192.168.155.46` -> `http://192.168.155.46:11434`).
- Assigns sequential provider IDs (`ollama1`, `ollama2`, ...) while preserving exact label casing and unrelated non-Ollama providers.
- Safely parses existing JSONC files with `//` comments, `/* ... */` block comments, and trailing commas while preserving URLs and custom non-`name` model options.
- Persists configured servers (`url` and `label`) in `$XDG_CONFIG_HOME/opencode/ollama_sync_hosts.json` (or `~/.config/opencode/ollama_sync_hosts.json`).
- Can inspect and load configured `ollama_*` servers from an existing `opencode.jsonc` via the **Load** button (with modal alerts if the file is missing, invalid, or has no Ollama servers).
- Runs network discovery in a background `QThread` worker so the UI stays responsive.
- Leaves `opencode.jsonc` untouched if no servers respond successfully.

## Prerequisites

- **Python:** 3.11 or newer
- **Package manager:** [`uv`](https://docs.astral.sh/uv/)
- **Linux note:** Qt 6 on Debian/Ubuntu requires standard X11/EGL system libraries (such as `libegl1`, `libgl1`, `libdbus-1-3`, `libxkbcommon-x11-0`, and `libxcb-cursor0`).

## Running Locally

Install dependencies and create the virtual environment:

```bash
uv sync
```

Launch the desktop application:

```bash
uv run opencode-ollama-sync
```

By default, the app targets `$XDG_CONFIG_HOME/opencode/opencode.jsonc` when `XDG_CONFIG_HOME` is set, or `~/.config/opencode/opencode.jsonc` otherwise.

## Running Tests

Run the `pytest` unit test suite:

```bash
uv run pytest -v
```

You can also verify the PySide6 GUI in headless environments:

```bash
QT_QPA_PLATFORM=offscreen uv run python -c "from PySide6 import QtWidgets; from opencode_ollama_sync.gui import OllamaSyncApp; app = QtWidgets.QApplication([]); win = OllamaSyncApp(); win.close()"
```

## Building Standalone Executables

Build a single-file desktop executable using PyInstaller on either Linux or Windows:

### Linux

```bash
uv sync
uv run pyinstaller --onefile --windowed --name opencode-ollama-sync src/opencode_ollama_sync/__main__.py
```

The binary will be written to `dist/opencode-ollama-sync`.

### Windows (PowerShell)

```powershell
uv sync
uv run pyinstaller --onefile --windowed --name opencode-ollama-sync src/opencode_ollama_sync/__main__.py
```

The executable will be written to `dist\opencode-ollama-sync.exe`.

## CI Builds

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs Ruff, Mypy, and `pytest` on pushes and pull requests to `main`.

[`.github/workflows/build.yml`](.github/workflows/build.yml) builds standalone Linux (`ubuntu-latest`) and Windows (`windows-latest`) executables on manual `workflow_dispatch` runs and on `v*` version tags, attaching both binaries automatically to the corresponding GitHub Release.

## License

Copyright (C) 2026 jefferson-norberto2.

This project is licensed under the GNU General Public License v3.0 — see the [LICENSE](LICENSE) file for details.
