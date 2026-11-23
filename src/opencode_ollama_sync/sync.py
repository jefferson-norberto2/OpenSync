"""Core backend logic for fetching Ollama models and updating opencode.jsonc."""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
from typing import Any, Sequence
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_OLLAMA_PORT = 11434
DEFAULT_TIMEOUT_SECONDS = 5.0
OPENCODE_SCHEMA_URL = "https://opencode.ai/config.json"
OPENCODE_OPENAI_PACKAGE = "@opencode/ai/providers/openai-compatible"

# Match double-quoted JSON strings in group 1 so comments or trailing commas
# inside strings (such as "http://...") are preserved untouched.
_JSONC_COMMENT_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|(/\*[\s\S]*?\*/|//[^\r\n]*)'
)
_TRAILING_COMMA_RE = re.compile(
    r'("(?:\\.|[^"\\])*")|,\s*([}\]])'
)


@dataclass(slots=True)
class OllamaHost:
    """Configuration for a single Ollama server on the network."""

    label: str
    url: str
    provider_id: str = ""


@dataclass(slots=True)
class HostSyncResult:
    """Per-host synchronization status returned by sync_ollama_hosts."""

    label: str
    url: str
    provider_id: str
    ok: bool
    model_count: int = 0
    message: str = ""


@dataclass(slots=True)
class SyncResult:
    """Aggregate synchronization outcome across all configured hosts."""

    results: list[HostSyncResult]
    config_path: Path
    updated: bool


@dataclass(slots=True)
class _FetchedHost:
    """Normalized host metadata and fetched model names for merging."""

    label: str
    provider_id: str
    provider_name: str
    base_url: str
    model_names: list[str]


def get_default_config_path() -> Path:
    """Return the default OpenCode configuration path respecting XDG_CONFIG_HOME."""
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base_dir = Path(xdg_config_home).expanduser() if xdg_config_home else Path.home() / ".config"
    return base_dir / "opencode" / "opencode.jsonc"


def get_hosts_file_path() -> Path:
    """Return the path used to persist configured Ollama servers between runs."""
    return Path.home() / ".config" / "opencode" / "ollama_sync_hosts.json"


def normalize_ollama_url(raw_url: str) -> str:
    """Normalize an Ollama host address into a scheme://host:port base URL."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Ollama server URL cannot be empty.")

    if re.match(r"^https?://", cleaned, re.IGNORECASE):
        url_with_scheme = cleaned
    else:
        if "://" in cleaned:
            scheme = cleaned.split("://", 1)[0]
            raise ValueError(f"Unsupported URL scheme {scheme!r}; use http:// or https://.")
        if re.match(r"^https?:/*$", cleaned, re.IGNORECASE):
            raise ValueError(f"Invalid Ollama server URL: {raw_url!r}")
        stripped = cleaned.rstrip("/")
        if not stripped:
            raise ValueError(f"Invalid Ollama server URL: {raw_url!r}")
        url_with_scheme = f"http://{stripped}"

    parsed = urllib.parse.urlsplit(url_with_scheme)
    scheme = parsed.scheme.lower()
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Invalid Ollama server URL: {raw_url!r}")

    # Reading parsed.port validates that any specified port is an integer in 0..65535.
    port = parsed.port
    if port is not None:
        netloc = parsed.netloc
    else:
        host_part = parsed.netloc[:-1] if parsed.netloc.endswith(":") else parsed.netloc
        netloc = f"{host_part}:{DEFAULT_OLLAMA_PORT}"

    path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))


def parse_jsonc(text: str) -> Any:
    """Strip JSONC comments and trailing commas, then parse as JSON."""
    without_comments = _JSONC_COMMENT_RE.sub(
        lambda match: match.group(1) if match.group(1) is not None else "",
        text,
    )
    cleaned = _TRAILING_COMMA_RE.sub(
        lambda match: match.group(1) if match.group(1) is not None else match.group(2),
        without_comments,
    )
    if not cleaned.strip():
        return {}
    return json.loads(cleaned)


def load_jsonc(path: Path | str) -> Any:
    """Read a UTF-8 JSONC file from disk and return the parsed JSON value."""
    content = Path(path).read_text(encoding="utf-8-sig")
    return parse_jsonc(content)


def load_hosts(path: Path | str | None = None) -> list[OllamaHost]:
    """Load saved Ollama server rows from disk, returning an empty list if absent."""
    hosts_path = Path(path).expanduser() if path is not None else get_hosts_file_path()
    if not hosts_path.exists():
        return []

    try:
        raw_data = json.loads(hosts_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []

    if not isinstance(raw_data, list):
        return []

    hosts: list[OllamaHost] = []
    for item in raw_data:
        if not isinstance(item, dict):
            continue
        label = item.get("label", "")
        url = item.get("url", "")
        provider_id = item.get("provider_id", "")
        hosts.append(
            OllamaHost(
                label=label if isinstance(label, str) else str(label),
                url=url if isinstance(url, str) else str(url),
                provider_id=provider_id if isinstance(provider_id, str) else str(provider_id),
            )
        )
    return hosts


def save_hosts(hosts: Sequence[OllamaHost], path: Path | str | None = None) -> Path:
    """Persist configured Ollama server rows to JSON on disk."""
    hosts_path = Path(path).expanduser() if path is not None else get_hosts_file_path()
    hosts_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "label": host.label.strip(),
            "url": host.url.strip(),
            "provider_id": host.provider_id.strip(),
        }
        for host in hosts
    ]
    serialized = json.dumps(payload, indent=4, ensure_ascii=False) + "\n"
    hosts_path.write_text(serialized, encoding="utf-8")
    return hosts_path


def _fetch_ollama_models(tags_url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> list[str]:
    """Query an Ollama /api/tags endpoint and return deduplicated model names."""
    with urllib.request.urlopen(tags_url, timeout=timeout) as response:
        raw_body = response.read()

    text = raw_body.decode("utf-8") if isinstance(raw_body, (bytes, bytearray)) else str(raw_body)
    payload = json.loads(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ValueError("Invalid /api/tags payload: expected JSON object containing a 'models' list.")

    model_names: list[str] = []
    for entry in payload["models"]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid model entry in /api/tags payload.")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Model entry in /api/tags payload is missing a valid 'name'.")
        if name not in model_names:
            model_names.append(name)
    return model_names


def _merge_provider_config(providers: dict[str, Any], fetched: _FetchedHost) -> None:
    """Merge a single successfully fetched Ollama provider into the providers dictionary."""
    existing_provider = providers.get(fetched.provider_id)
    if not isinstance(existing_provider, dict):
        provider_cfg: dict[str, Any] = {
            "name": fetched.provider_name,
            "package": OPENCODE_OPENAI_PACKAGE,
            "settings": {"baseURL": fetched.base_url},
            "models": {},
        }
    else:
        provider_cfg = existing_provider
        provider_cfg["name"] = fetched.provider_name
        provider_cfg.setdefault("package", OPENCODE_OPENAI_PACKAGE)
        if not isinstance(provider_cfg.get("settings"), dict):
            provider_cfg["settings"] = {}
        provider_cfg["settings"]["baseURL"] = fetched.base_url

    existing_models = (
        provider_cfg.get("models")
        if isinstance(provider_cfg.get("models"), dict)
        else {}
    )
    label_suffix = fetched.label.capitalize()
    rebuilt_models: dict[str, Any] = {}
    for model_name in fetched.model_names:
        existing_entry = existing_models.get(model_name)
        if isinstance(existing_entry, dict):
            rebuilt_models[model_name] = existing_entry
        else:
            rebuilt_models[model_name] = {"name": f"{model_name} {label_suffix}"}

    provider_cfg["models"] = rebuilt_models
    providers[fetched.provider_id] = provider_cfg


def sync_ollama_hosts(
    hosts: Sequence[OllamaHost],
    config_path: Path | str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> SyncResult:
    """Fetch models from configured Ollama hosts and update opencode.jsonc."""
    target_path = (
        Path(config_path).expanduser()
        if config_path is not None
        else get_default_config_path()
    )

    results: list[HostSyncResult] = []
    fetched_hosts: list[_FetchedHost] = []

    for host in hosts:
        label = host.label.strip()
        raw_url = host.url.strip()
        custom_provider_id = host.provider_id.strip()

        if not label:
            results.append(
                HostSyncResult(
                    label=raw_url or "<unnamed>",
                    url=raw_url,
                    provider_id=custom_provider_id,
                    ok=False,
                    message="Missing server label.",
                )
            )
            continue

        if not raw_url:
            results.append(
                HostSyncResult(
                    label=label,
                    url="",
                    provider_id=custom_provider_id or f"ollama_{label.lower()}",
                    ok=False,
                    message="Missing server URL.",
                )
            )
            continue

        try:
            normalized_url = normalize_ollama_url(raw_url)
        except ValueError as exc:
            results.append(
                HostSyncResult(
                    label=label,
                    url=raw_url,
                    provider_id=custom_provider_id or f"ollama_{label.lower()}",
                    ok=False,
                    message=str(exc),
                )
            )
            continue

        provider_id = custom_provider_id or f"ollama_{label.lower()}"
        provider_name = f"Ollama {label.capitalize()}"
        base_url = f"{normalized_url}/v1"
        tags_url = f"{normalized_url}/api/tags"

        try:
            model_names = _fetch_ollama_models(tags_url, timeout=timeout)
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            results.append(
                HostSyncResult(
                    label=label,
                    url=normalized_url,
                    provider_id=provider_id,
                    ok=False,
                    message=f"Failed to query {tags_url}: {exc}",
                )
            )
            continue

        fetched_hosts.append(
            _FetchedHost(
                label=label,
                provider_id=provider_id,
                provider_name=provider_name,
                base_url=base_url,
                model_names=model_names,
            )
        )
        results.append(
            HostSyncResult(
                label=label,
                url=normalized_url,
                provider_id=provider_id,
                ok=True,
                model_count=len(model_names),
                message=f"Synced {len(model_names)} model(s).",
            )
        )

    if not fetched_hosts:
        return SyncResult(results=results, config_path=target_path, updated=False)

    if target_path.exists():
        config = load_jsonc(target_path)
        if not isinstance(config, dict):
            raise ValueError(
                f"Expected a JSON object in {target_path}, found {type(config).__name__}."
            )
    else:
        config = {}

    config.setdefault("$schema", OPENCODE_SCHEMA_URL)
    if not isinstance(config.get("providers"), dict):
        config["providers"] = {}

    providers: dict[str, Any] = config["providers"]
    for fetched in fetched_hosts:
        _merge_provider_config(providers, fetched)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(config, indent=4, ensure_ascii=False) + "\n"
    target_path.write_text(serialized, encoding="utf-8")

    return SyncResult(results=results, config_path=target_path, updated=True)
