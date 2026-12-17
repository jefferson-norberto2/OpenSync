"""Core backend logic for fetching Ollama models and updating opencode.jsonc."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
from typing import Any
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
class InspectedProvider:
    """Ollama provider metadata extracted from an existing opencode.jsonc file."""

    provider_id: str
    label: str
    url: str
    models: list[str]


@dataclass(slots=True)
class _FetchedHost:
    """Normalized host metadata and fetched model names for merging."""

    label: str
    provider_id: str
    provider_name: str
    base_url: str
    model_names: list[str]
    result_index: int


def _get_opencode_config_dir() -> Path:
    """Return the OpenCode configuration directory respecting XDG_CONFIG_HOME."""
    xdg_config_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base_dir = Path(xdg_config_home).expanduser() if xdg_config_home else Path.home() / ".config"
    return base_dir / "opencode"


def get_default_config_path() -> Path:
    """Return the default OpenCode configuration path respecting XDG_CONFIG_HOME."""
    return _get_opencode_config_dir() / "opencode.jsonc"


def get_hosts_file_path() -> Path:
    """Return the path used to persist configured Ollama servers between runs."""
    return _get_opencode_config_dir() / "ollama_sync_hosts.json"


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


_SEQUENTIAL_OLLAMA_KEY_RE = re.compile(r"^ollama(\d+)$", re.IGNORECASE)


def _extract_provider_label(provider_id: str, raw_name: object) -> str:
    """Derive a clean server label from a provider name or provider key."""
    if isinstance(raw_name, str):
        stripped_name = raw_name.strip()
        if stripped_name.lower().startswith("ollama "):
            extracted = stripped_name[len("ollama "):].strip()
            if extracted:
                return extracted
        elif stripped_name and stripped_name.lower() != "ollama":
            return stripped_name

    lowered_id = provider_id.lower()
    if lowered_id.startswith("ollama_"):
        suffix = provider_id[len("ollama_"):].strip("_- ")
        if suffix:
            return suffix.capitalize()
    elif lowered_id.startswith("ollama"):
        suffix = provider_id[len("ollama"):].strip("_- ")
        if suffix:
            return suffix.capitalize() if not suffix.isdigit() else provider_id
    return provider_id


def _is_ollama_provider_entry(provider_id: str, provider_cfg: Any) -> bool:
    """Return True if a provider entry is managed as an Ollama provider."""
    if provider_id.lower().startswith("ollama"):
        return True
    return (
        isinstance(provider_cfg, dict)
        and provider_cfg.get("package") == OPENCODE_OPENAI_PACKAGE
    )


def _is_ollama_provider(provider_id: str, provider_cfg: dict[str, Any]) -> bool:
    """Return True if a provider entry represents an Ollama server."""
    if _is_ollama_provider_entry(provider_id, provider_cfg):
        return True
    raw_name = provider_cfg.get("name")
    return isinstance(raw_name, str) and raw_name.strip().lower().startswith("ollama")


def _provider_sort_key(item: tuple[int, InspectedProvider]) -> tuple[int, int]:
    """Order sequential ollama1..ollamaN providers numerically ahead of legacy keys."""
    original_index, provider = item
    match = _SEQUENTIAL_OLLAMA_KEY_RE.match(provider.provider_id)
    if match:
        return (0, int(match.group(1)))
    return (1, original_index)


def inspect_config_providers(config_path: Path | str) -> list[InspectedProvider]:
    """Read an opencode.jsonc file and return configured Ollama provider entries."""
    target_path = Path(config_path).expanduser()
    config = load_jsonc(target_path)
    if not isinstance(config, dict):
        raise ValueError(
            f"Expected a JSON object in {target_path}, found {type(config).__name__}."
        )

    providers = config.get("providers")
    if not isinstance(providers, dict):
        return []

    inspected: list[InspectedProvider] = []
    for provider_id, provider_cfg in providers.items():
        if not isinstance(provider_id, str) or not isinstance(provider_cfg, dict):
            continue
        if not _is_ollama_provider(provider_id, provider_cfg):
            continue

        label = _extract_provider_label(provider_id, provider_cfg.get("name"))

        settings = provider_cfg.get("settings")
        raw_base_url = settings.get("baseURL", "") if isinstance(settings, dict) else ""
        if isinstance(raw_base_url, str):
            url = raw_base_url.strip().rstrip("/")
            if url.lower().endswith("/v1"):
                url = url[:-3].rstrip("/")
        else:
            url = ""

        raw_models = provider_cfg.get("models")
        if isinstance(raw_models, dict):
            models = [str(key) for key in raw_models]
        elif isinstance(raw_models, list):
            models = [str(item) for item in raw_models if isinstance(item, str)]
        else:
            models = []

        inspected.append(
            InspectedProvider(
                provider_id=provider_id,
                label=label,
                url=url,
                models=models,
            )
        )

    ordered = sorted(enumerate(inspected), key=_provider_sort_key)
    return [provider for _, provider in ordered]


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
        # Ignore any legacy provider_id field from older persistence files.
        hosts.append(
            OllamaHost(
                label=label if isinstance(label, str) else str(label),
                url=url if isinstance(url, str) else str(url),
            )
        )
    return hosts


def save_hosts(hosts: Sequence[OllamaHost], path: Path | str | None = None) -> Path:
    """Persist configured Ollama server rows to JSON on disk."""
    hosts_path = Path(path).expanduser() if path is not None else get_hosts_file_path()
    hosts_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "url": host.url.strip(),
            "label": host.label.strip(),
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
        raise ValueError(
            "Invalid /api/tags payload: expected JSON object containing a 'models' list."
        )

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


def _normalize_base_url_for_match(raw_base_url: object) -> str | None:
    """Normalize an existing provider settings.baseURL into scheme://host:port/v1."""
    if not isinstance(raw_base_url, str):
        return None
    cleaned = raw_base_url.strip().rstrip("/")
    if not cleaned:
        return None
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    try:
        return f"{normalize_ollama_url(cleaned)}/v1"
    except ValueError:
        return None


def _build_provider_config(
    fetched: _FetchedHost,
    previous_provider: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build a fresh Ollama provider dict while preserving non-name custom model keys."""
    settings: dict[str, Any] = {}
    prev_models: dict[str, Any] = {}
    if isinstance(previous_provider, dict):
        prev_settings = previous_provider.get("settings")
        if isinstance(prev_settings, dict):
            settings = dict(prev_settings)
        raw_prev_models = previous_provider.get("models")
        if isinstance(raw_prev_models, dict):
            prev_models = raw_prev_models

    settings["baseURL"] = fetched.base_url

    rebuilt_models: dict[str, Any] = {}
    for model_name in fetched.model_names:
        prev_entry = prev_models.get(model_name)
        entry = dict(prev_entry) if isinstance(prev_entry, dict) else {}
        entry["name"] = f"{model_name} {fetched.label}"
        rebuilt_models[model_name] = entry

    return {
        "name": fetched.provider_name,
        "package": OPENCODE_OPENAI_PACKAGE,
        "settings": settings,
        "models": rebuilt_models,
    }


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

        if not label:
            results.append(
                HostSyncResult(
                    label=raw_url or "<unnamed>",
                    url=raw_url,
                    provider_id="",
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
                    provider_id="",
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
                    provider_id="",
                    ok=False,
                    message=str(exc),
                )
            )
            continue

        provider_name = f"Ollama {label}"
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
                    provider_id="",
                    ok=False,
                    message=f"Failed to query {tags_url}: {exc}",
                )
            )
            continue

        result_index = len(results)
        fetched_hosts.append(
            _FetchedHost(
                label=label,
                provider_id="",
                provider_name=provider_name,
                base_url=base_url,
                model_names=model_names,
                result_index=result_index,
            )
        )
        results.append(
            HostSyncResult(
                label=label,
                url=normalized_url,
                provider_id="",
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
    existing_providers = config.get("providers")
    if not isinstance(existing_providers, dict):
        existing_providers = {}

    preserved_providers: dict[str, Any] = {}
    existing_by_url: dict[str, dict[str, Any]] = {}
    for key, value in existing_providers.items():
        if isinstance(key, str) and _is_ollama_provider_entry(key, value):
            if isinstance(value, dict):
                settings = value.get("settings")
                if isinstance(settings, dict):
                    norm_url = _normalize_base_url_for_match(settings.get("baseURL"))
                    if norm_url and norm_url not in existing_by_url:
                        existing_by_url[norm_url] = value
        else:
            preserved_providers[key] = value

    rebuilt_providers: dict[str, Any] = dict(preserved_providers)
    for index, fetched in enumerate(fetched_hosts, start=1):
        target_provider_id = f"ollama{index}"
        previous_provider = existing_by_url.get(fetched.base_url)
        rebuilt_providers[target_provider_id] = _build_provider_config(
            fetched, previous_provider
        )
        results[fetched.result_index].provider_id = target_provider_id

    config["providers"] = rebuilt_providers

    target_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(config, indent=4, ensure_ascii=False) + "\n"
    target_path.write_text(serialized, encoding="utf-8")

    return SyncResult(results=results, config_path=target_path, updated=True)
