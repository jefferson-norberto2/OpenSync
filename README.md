# OpenCode Ollama Sync

A lightweight, cross-platform (Linux and Windows) desktop application in pure Python that discovers models from one or more Ollama servers on your local network and updates your OpenCode configuration file (`opencode.jsonc`).

## Features

- Zero third-party runtime dependencies (uses only the Python standard library).
- Normalizes host addresses automatically (e.g. `192.168.155.46` -> `http://192.168.155.46:11434`).
- Safely parses existing JSONC files with `//` comments, `/* ... */` block comments, and trailing commas while preserving URLs and custom model settings.
- Persists configured servers in `~/.config/opencode/ollama_sync_hosts.json`.
- Runs network discovery in a background thread so the Tkinter UI stays responsive.
- Leaves `opencode.jsonc` untouched if no servers respond successfully.

## Prerequisites

- **Python:** 3.11 or newer
- **Package manager:** [`uv`](https://docs.astral.sh/uv/)
- **Linux note:** If building or running against system Python on Debian/Ubuntu, ensure Tkinter is installed (`sudo apt-get install python3-tk`).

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
uv run pytest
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

[`.github/workflows/build.yml`](.github/workflows/build.yml) builds standalone Linux (`ubuntu-latest`) and Windows (`windows-latest`) executables on manual `workflow_dispatch` runs and on `v*` version tags.
