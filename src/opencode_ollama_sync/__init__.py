"""OpenCode Ollama Sync package."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from opencode_ollama_sync.sync import (
    HostSyncResult,
    InspectedProvider,
    OllamaHost,
    SyncResult,
    get_default_config_path,
    get_hosts_file_path,
    inspect_config_providers,
    load_hosts,
    load_jsonc,
    normalize_ollama_url,
    parse_jsonc,
    save_hosts,
    sync_ollama_hosts,
)

try:
    __version__ = version("opencode-ollama-sync")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "HostSyncResult",
    "InspectedProvider",
    "OllamaHost",
    "SyncResult",
    "__version__",
    "get_default_config_path",
    "get_hosts_file_path",
    "inspect_config_providers",
    "load_hosts",
    "load_jsonc",
    "normalize_ollama_url",
    "parse_jsonc",
    "save_hosts",
    "sync_ollama_hosts",
]
