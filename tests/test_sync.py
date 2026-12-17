"""Unit tests for opencode_ollama_sync.sync."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from opencode_ollama_sync import __version__
from opencode_ollama_sync.sync import (
    OPENCODE_OPENAI_PACKAGE,
    OPENCODE_SCHEMA_URL,
    InspectedProvider,
    OllamaHost,
    get_default_config_path,
    get_hosts_file_path,
    inspect_config_providers,
    load_hosts,
    load_jsonc,
    normalize_ollama_url,
    save_hosts,
    sync_ollama_hosts,
)


def _mock_urlopen_response(payload: object | bytes) -> MagicMock:
    """Create a context-manager mock mimicking urllib.request.urlopen()."""
    raw = (
        payload
        if isinstance(payload, (bytes, bytearray))
        else json.dumps(payload).encode("utf-8")
    )
    response = MagicMock()
    response.read.return_value = raw
    cm = MagicMock()
    cm.__enter__.return_value = response
    cm.__exit__.return_value = False
    return cm


class TestNormalizeOllamaUrl:
    """Tests for normalize_ollama_url."""

    @pytest.mark.parametrize(
        ("raw_url", "expected"),
        [
            ("192.168.155.46", "http://192.168.155.46:11434"),
            ("192.168.155.46/", "http://192.168.155.46:11434"),
            ("192.168.155.46:11434", "http://192.168.155.46:11434"),
            ("192.168.155.46:8080", "http://192.168.155.46:8080"),
            ("http://192.168.155.46:11434", "http://192.168.155.46:11434"),
            ("http://192.168.155.46:11434/", "http://192.168.155.46:11434"),
            ("http://192.168.155.46///", "http://192.168.155.46:11434"),
            ("https://ollama.local/", "https://ollama.local:11434"),
            ("https://ollama.local:8443/", "https://ollama.local:8443"),
            ("  192.168.155.46  ", "http://192.168.155.46:11434"),
        ],
    )
    def test_valid_inputs(self, raw_url: str, expected: str) -> None:
        assert normalize_ollama_url(raw_url) == expected

    @pytest.mark.parametrize(
        "raw_url", ["", "   ", "/", "ftp://192.168.1.10", "http://", "http:///", "http:"]
    )
    def test_invalid_inputs_raise_value_error(self, raw_url: str) -> None:
        with pytest.raises(ValueError):
            normalize_ollama_url(raw_url)


class TestLoadJsonc:
    """Tests for load_jsonc."""

    def test_parses_comments_urls_and_trailing_commas(self, tmp_path: Path) -> None:
        config_file = tmp_path / "opencode.jsonc"
        config_file.write_text(
            """// Top-level configuration comment
{
    "$schema": "https://opencode.ai/config.json", // inline comment
    /* Multi-line
       block comment with // nested markers */
    "providers": {
        "ollama_home": {
            "name": "Ollama Home",
            "settings": {
                "baseURL": "http://192.168.155.46:11434/v1", // keep URL slashes
                "note": "keep /* literal */ and , } inside string",
            },
            "tags": [
                "local",
                "fast", // trailing comment before bracket
            ],
        },
    },
}
""",
            encoding="utf-8",
        )

        parsed = load_jsonc(config_file)
        assert parsed == {
            "$schema": "https://opencode.ai/config.json",
            "providers": {
                "ollama_home": {
                    "name": "Ollama Home",
                    "settings": {
                        "baseURL": "http://192.168.155.46:11434/v1",
                        "note": "keep /* literal */ and , } inside string",
                    },
                    "tags": ["local", "fast"],
                }
            },
        }

    def test_invalid_jsonc_raises_json_decode_error(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "bad.jsonc"
        bad_file.write_text("{ invalid jsonc", encoding="utf-8")

        with pytest.raises(json.JSONDecodeError):
            load_jsonc(bad_file)


class TestPathsAndHostPersistence:
    """Tests for default config path resolution and host list persistence."""

    def test_default_config_path_uses_xdg_config_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        xdg_dir = tmp_path / "xdg"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
        assert get_default_config_path() == xdg_dir / "opencode" / "opencode.jsonc"

    def test_default_config_path_falls_back_to_home(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        assert (
            get_default_config_path()
            == Path.home() / ".config" / "opencode" / "opencode.jsonc"
        )

    def test_hosts_file_path_uses_xdg_config_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        xdg_dir = tmp_path / "xdg"
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_dir))
        assert get_hosts_file_path() == xdg_dir / "opencode" / "ollama_sync_hosts.json"

    def test_hosts_file_path_falls_back_to_home(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        assert (
            get_hosts_file_path()
            == Path.home() / ".config" / "opencode" / "ollama_sync_hosts.json"
        )

    def test_package_exposes_version(self) -> None:
        assert isinstance(__version__, str)
        assert __version__ != ""

    def test_save_and_load_hosts_round_trip(self, tmp_path: Path) -> None:
        hosts_file = tmp_path / "nested" / "ollama_sync_hosts.json"
        hosts = [
            OllamaHost(label="Desktop", url="192.168.155.46"),
            OllamaHost(label="Jetson", url="http://10.0.0.5:11434"),
        ]

        save_hosts(hosts, hosts_file)
        saved_json = json.loads(hosts_file.read_text(encoding="utf-8"))
        assert saved_json == [
            {"url": "192.168.155.46", "label": "Desktop"},
            {"url": "http://10.0.0.5:11434", "label": "Jetson"},
        ]

        loaded = load_hosts(hosts_file)
        assert loaded == hosts

    def test_load_hosts_ignores_legacy_provider_id(self, tmp_path: Path) -> None:
        hosts_file = tmp_path / "ollama_sync_hosts.json"
        hosts_file.write_text(
            json.dumps(
                [
                    {
                        "label": "Jetson",
                        "url": "192.168.155.46",
                        "provider_id": "legacy_custom_id",
                    }
                ]
            ),
            encoding="utf-8",
        )

        loaded = load_hosts(hosts_file)
        assert loaded == [OllamaHost(label="Jetson", url="192.168.155.46")]

    def test_load_hosts_returns_empty_when_missing_or_corrupt(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "does_not_exist.json"
        assert load_hosts(missing) == []

        corrupt = tmp_path / "corrupt.json"
        corrupt.write_text("{bad json", encoding="utf-8")
        assert load_hosts(corrupt) == []


class TestSyncOllamaHosts:
    """Tests for sync_ollama_hosts."""

    def test_creates_new_config_with_sequential_providers_and_preserves_casing(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "opencode" / "opencode.jsonc"
        hosts = [
            OllamaHost(label="desktop", url="192.168.155.46"),
            OllamaHost(label="  Jetson SAF  ", url="http://10.0.0.12:11435/"),
            OllamaHost(label="Lux", url="127.0.0.2"),
        ]

        def fake_urlopen(url: str, timeout: float = 5.0) -> MagicMock:
            assert timeout == 5.0
            if url == "http://192.168.155.46:11434/api/tags":
                return _mock_urlopen_response(
                    {"models": [{"name": "llama3.2:latest"}, {"name": "qwen2.5:14b"}]}
                )
            if url == "http://10.0.0.12:11435/api/tags":
                return _mock_urlopen_response({"models": [{"name": "mistral:7b"}]})
            if url == "http://127.0.0.2:11434/api/tags":
                return _mock_urlopen_response({"models": [{"name": "bonsai-2:27b"}]})
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            summary = sync_ollama_hosts(hosts, config_path=target)

        assert summary.updated is True
        assert summary.config_path == target
        assert len(summary.results) == 3
        assert all(r.ok for r in summary.results)
        assert [r.provider_id for r in summary.results] == [
            "ollama1",
            "ollama2",
            "ollama3",
        ]
        assert [r.model_count for r in summary.results] == [2, 1, 1]

        raw_text = target.read_text(encoding="utf-8")
        assert raw_text.endswith("\n")
        assert '    "$schema":' in raw_text

        saved = json.loads(raw_text)
        assert saved == {
            "$schema": OPENCODE_SCHEMA_URL,
            "providers": {
                "ollama1": {
                    "name": "Ollama desktop",
                    "package": OPENCODE_OPENAI_PACKAGE,
                    "settings": {"baseURL": "http://192.168.155.46:11434/v1"},
                    "models": {
                        "llama3.2:latest": {"name": "llama3.2:latest desktop"},
                        "qwen2.5:14b": {"name": "qwen2.5:14b desktop"},
                    },
                },
                "ollama2": {
                    "name": "Ollama Jetson SAF",
                    "package": OPENCODE_OPENAI_PACKAGE,
                    "settings": {"baseURL": "http://10.0.0.12:11435/v1"},
                    "models": {
                        "mistral:7b": {"name": "mistral:7b Jetson SAF"},
                    },
                },
                "ollama3": {
                    "name": "Ollama Lux",
                    "package": OPENCODE_OPENAI_PACKAGE,
                    "settings": {"baseURL": "http://127.0.0.2:11434/v1"},
                    "models": {
                        "bonsai-2:27b": {"name": "bonsai-2:27b Lux"},
                    },
                },
            },
        }

    def test_rebuilds_ollama_providers_updates_model_names_and_preserves_custom_options(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "opencode.jsonc"
        target.write_text(
            """// User config
{
    "$schema": "https://opencode.ai/config.json",
    "theme": "tokyonight",
    "providers": {
        "anthropic": {
            "name": "Anthropic",
        },
        "ollama_jetson": {
            "name": "Ollama Jetson",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://192.168.155.46:11434/v1",
                "headers": {"X-Custom": "1"},
            },
            "models": {
                "llama3.2:latest": {
                    "name": "llama3.2:latest Jetson",
                    "limit": {"context": 32768},
                },
                "deleted-model:latest": {
                    "name": "Should Be Removed",
                },
            },
        },
        "custom_compat": {
            "name": "Removed Compat Provider",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://10.0.0.99:11434/v1",
            },
        },
    },
}
""",
            encoding="utf-8",
        )

        hosts = [OllamaHost(label="Jetson SAF", url="192.168.155.46:11434")]
        payload = {
            "models": [
                {"name": "llama3.2:latest"},
                {"name": "deepseek-r1:8b"},
            ]
        }

        with patch(
            "urllib.request.urlopen",
            return_value=_mock_urlopen_response(payload),
        ):
            summary = sync_ollama_hosts(hosts, config_path=target)

        assert summary.updated is True
        assert [r.provider_id for r in summary.results] == ["ollama1"]
        saved = json.loads(target.read_text(encoding="utf-8"))

        assert saved["theme"] == "tokyonight"
        assert list(saved["providers"].keys()) == ["anthropic", "ollama1"]
        assert saved["providers"]["anthropic"] == {"name": "Anthropic"}

        jetson_cfg = saved["providers"]["ollama1"]
        assert jetson_cfg["name"] == "Ollama Jetson SAF"
        assert jetson_cfg["settings"] == {
            "baseURL": "http://192.168.155.46:11434/v1",
            "headers": {"X-Custom": "1"},
        }
        assert jetson_cfg["models"] == {
            "llama3.2:latest": {
                "name": "llama3.2:latest Jetson SAF",
                "limit": {"context": 32768},
            },
            "deepseek-r1:8b": {"name": "deepseek-r1:8b Jetson SAF"},
        }

    def test_partial_failure_warns_and_assigns_sequential_ids_to_reachable_hosts(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "opencode.jsonc"
        hosts = [
            OllamaHost(label="offline", url="192.168.155.10"),
            OllamaHost(label="badjson", url="192.168.155.11"),
            OllamaHost(label="Online Node", url="192.168.155.12"),
        ]

        def fake_urlopen(url: str, timeout: float = 5.0) -> MagicMock:
            if "192.168.155.10" in url:
                raise urllib.error.URLError("Connection refused")
            if "192.168.155.11" in url:
                return _mock_urlopen_response(b"{not valid json")
            if "192.168.155.12" in url:
                return _mock_urlopen_response({"models": [{"name": "phi4:latest"}]})
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            summary = sync_ollama_hosts(hosts, config_path=target)

        assert summary.updated is True
        assert [r.ok for r in summary.results] == [False, False, True]
        assert [r.provider_id for r in summary.results] == ["", "", "ollama1"]
        saved = json.loads(target.read_text(encoding="utf-8"))
        assert list(saved["providers"].keys()) == ["ollama1"]
        assert saved["providers"]["ollama1"]["name"] == "Ollama Online Node"

    def test_does_not_create_or_modify_file_when_all_hosts_fail(
        self, tmp_path: Path
    ) -> None:
        nonexistent_target = tmp_path / "missing" / "opencode.jsonc"
        hosts = [OllamaHost(label="home", url="192.168.155.46")]

        with patch(
            "urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            summary = sync_ollama_hosts(hosts, config_path=nonexistent_target)

        assert summary.updated is False
        assert len(summary.results) == 1
        assert summary.results[0].ok is False
        assert not nonexistent_target.exists()

        existing_target = tmp_path / "existing.jsonc"
        original_content = '// keep untouched\n{\n    "providers": {},\n}\n'
        existing_target.write_text(original_content, encoding="utf-8")

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("Network unreachable"),
        ):
            summary_existing = sync_ollama_hosts(hosts, config_path=existing_target)

        assert summary_existing.updated is False
        assert summary_existing.results[0].ok is False
        assert existing_target.read_text(encoding="utf-8") == original_content

    def test_label_rename_updates_all_model_names_and_drops_stale_providers(
        self, tmp_path: Path
    ) -> None:
        target = tmp_path / "opencode.jsonc"
        target.write_text(
            json.dumps(
                {
                    "$schema": "https://opencode.ai/config.json",
                    "providers": {
                        "anthropic": {
                            "name": "Anthropic",
                        },
                        "ollama2": {
                            "name": "Ollama Lux",
                            "package": "@opencode/ai/providers/openai-compatible",
                            "settings": {
                                "baseURL": "http://127.0.0.2:11434/v1",
                            },
                            "models": {
                                "bonsai-2:27b": {
                                    "name": "bonsai-2:27b Lux",
                                    "options": {"num_ctx": 8192},
                                },
                            },
                        },
                        "ollama1": {
                            "name": "Ollama Jetson",
                            "package": "@opencode/ai/providers/openai-compatible",
                            "settings": {
                                "baseURL": "http://127.0.0.1:11434/v1",
                            },
                            "models": {
                                "gemma4:31b": {"name": "gemma4:31b Jetson"},
                            },
                        },
                        "ollama_stale": {
                            "name": "Ollama Removed",
                            "package": "@opencode/ai/providers/openai-compatible",
                            "settings": {"baseURL": "http://10.0.0.8:11434/v1"},
                        },
                    },
                },
                indent=4,
            ),
            encoding="utf-8-sig",
        )

        hosts = [
            OllamaHost(label="Lux Pro", url="127.0.0.2"),
            OllamaHost(label="Jetson SAF", url="127.0.0.1:11434"),
        ]

        def fake_urlopen(url: str, timeout: float = 5.0) -> MagicMock:
            if url == "http://127.0.0.2:11434/api/tags":
                return _mock_urlopen_response(
                    {
                        "models": [
                            {"name": "bonsai-2:27b"},
                            {"name": "muse-glimmer:30b"},
                        ]
                    }
                )
            if url == "http://127.0.0.1:11434/api/tags":
                return _mock_urlopen_response({"models": [{"name": "gemma4:31b"}]})
            raise AssertionError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            summary = sync_ollama_hosts(hosts, config_path=target)

        assert summary.updated is True
        assert [r.provider_id for r in summary.results] == ["ollama1", "ollama2"]

        saved = json.loads(target.read_text(encoding="utf-8"))
        assert list(saved["providers"].keys()) == ["anthropic", "ollama1", "ollama2"]
        assert saved["providers"]["anthropic"] == {"name": "Anthropic"}
        assert saved["providers"]["ollama1"] == {
            "name": "Ollama Lux Pro",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": "http://127.0.0.2:11434/v1"},
            "models": {
                "bonsai-2:27b": {
                    "name": "bonsai-2:27b Lux Pro",
                    "options": {"num_ctx": 8192},
                },
                "muse-glimmer:30b": {"name": "muse-glimmer:30b Lux Pro"},
            },
        }
        assert saved["providers"]["ollama2"] == {
            "name": "Ollama Jetson SAF",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {"baseURL": "http://127.0.0.1:11434/v1"},
            "models": {
                "gemma4:31b": {"name": "gemma4:31b Jetson SAF"},
            },
        }


class TestInspectConfigProviders:
    """Tests for inspect_config_providers."""

    def test_extracts_ollama_providers_and_ignores_others(self, tmp_path: Path) -> None:
        config_file = tmp_path / "opencode.jsonc"
        config_file.write_text(
            """// Existing OpenCode config
{
    "providers": {
        "anthropic": {
            "name": "Anthropic",
        },
        "ollama_jetson": {
            "name": "Ollama Jetson",
            "settings": {
                "baseURL": "http://192.168.155.46:11434/v1/",
            },
            "models": {
                "llama3.2:latest": {"name": "llama3.2:latest Jetson"},
                "qwen2.5:7b": {"name": "qwen2.5:7b Jetson"},
            },
        },
        "ollama_lab": {
            "settings": {
                "baseURL": "http://10.0.0.12:11435/v1",
            },
            "models": {},
        },
    },
}
""",
            encoding="utf-8",
        )

        providers = inspect_config_providers(config_file)
        assert providers == [
            InspectedProvider(
                provider_id="ollama_jetson",
                label="Jetson",
                url="http://192.168.155.46:11434",
                models=["llama3.2:latest", "qwen2.5:7b"],
            ),
            InspectedProvider(
                provider_id="ollama_lab",
                label="Lab",
                url="http://10.0.0.12:11435",
                models=[],
            ),
        ]

    def test_returns_empty_list_when_no_ollama_providers_exist(
        self, tmp_path: Path
    ) -> None:
        config_file = tmp_path / "opencode.jsonc"
        config_file.write_text(
            '{"providers": {"openai": {"name": "OpenAI"}}}',
            encoding="utf-8",
        )
        assert inspect_config_providers(config_file) == []

    def test_raises_for_missing_or_invalid_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            inspect_config_providers(tmp_path / "missing.jsonc")

        bad_file = tmp_path / "invalid.jsonc"
        bad_file.write_text("{bad jsonc", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            inspect_config_providers(bad_file)

    def test_parses_target_schema_with_numbered_keys_and_utf8_bom(
        self, tmp_path: Path
    ) -> None:
        config_file = tmp_path / "opencode.jsonc"
        payload = """// User OpenCode configuration
{
    "$schema": "https://opencode.ai/config.json",
    "providers": {
        "ollama10": {
            "name": "Ollama Studio X",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://127.0.0.10:11434/v1"
            },
            "models": {
                "qwen3:8b": {
                    "name": "qwen3:8b Studio X"
                }
            }
        },
        "ollama2": {
            "name": "Ollama Lux",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://127.0.0.2:11434/v1"
            },
            "models": {
                "bonsai-2:27b": {
                    "name": "bonsai-2:27b Lux"
                },
                "muse-glimmer:30b": {
                    "name": "muse-glimmer:30b Lux"
                },
            }
        },
        "ollama1": {
            "name": "Ollama Jetson SAF",
            "package": "@opencode/ai/providers/openai-compatible",
            "settings": {
                "baseURL": "http://127.0.0.1:11434/v1"
            },
            "models": {
                "gemma4:31b": {
                    "name": "gemma4:31b Jetson SAF"
                }
            }
        }
    }
}
"""
        config_file.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))

        providers = inspect_config_providers(config_file)
        assert providers == [
            InspectedProvider(
                provider_id="ollama1",
                label="Jetson SAF",
                url="http://127.0.0.1:11434",
                models=["gemma4:31b"],
            ),
            InspectedProvider(
                provider_id="ollama2",
                label="Lux",
                url="http://127.0.0.2:11434",
                models=["bonsai-2:27b", "muse-glimmer:30b"],
            ),
            InspectedProvider(
                provider_id="ollama10",
                label="Studio X",
                url="http://127.0.0.10:11434",
                models=["qwen3:8b"],
            ),
        ]

    def test_handles_malformed_provider_fields_gracefully(self, tmp_path: Path) -> None:
        config_file = tmp_path / "opencode.jsonc"
        config_file.write_text(
            json.dumps(
                {
                    "providers": {
                        "ollama3": {
                            "name": None,
                            "settings": None,
                            "models": None,
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        providers = inspect_config_providers(config_file)
        assert providers == [
            InspectedProvider(
                provider_id="ollama3",
                label="ollama3",
                url="",
                models=[],
            )
        ]
