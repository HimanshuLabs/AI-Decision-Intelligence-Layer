"""Application settings for AI-Decision-Intelligence-Layer.

This module intentionally uses only the Python standard library for now.
Checkpoint 2 should establish a stable local-first configuration layer before
we add extraction, embeddings, vector stores, retrieval, or API code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any


class AppMode(StrEnum):
    """Supported runtime modes."""

    LOCAL = "local"
    TEST = "test"
    PRODUCTION = "production"


class ProviderMode(StrEnum):
    """Supported provider modes.

    LOCAL means no paid external provider is used.
    NONE means the capability is intentionally disabled.
    """

    LOCAL = "local"
    NONE = "none"
    OPENAI = "openai"
    PINECONE = "pinecone"


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "local.yaml"
DEFAULT_ENV_PATH = PROJECT_ROOT / ".env"


@dataclass(frozen=True)
class Settings:
    """Typed application settings."""

    app_name: str
    app_mode: AppMode
    environment: str

    project_root: Path
    config_path: Path
    data_dir: Path
    generated_data_dir: Path
    logs_dir: Path

    log_level: str
    request_id_header: str

    embedding_provider: ProviderMode
    vector_store_provider: ProviderMode
    llm_provider: ProviderMode

    enable_paid_providers: bool
    enable_openai: bool
    enable_pinecone: bool


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value

    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False

    msg = f"Invalid boolean value: {value!r}"
    raise ValueError(msg)


def _parse_scalar(value: str) -> str | bool:
    stripped = value.strip()

    if not stripped:
        return ""

    if stripped.startswith(("'", '"')) and stripped.endswith(("'", '"')):
        return stripped[1:-1]

    lowered = stripped.lower()
    if lowered in {"true", "false", "yes", "no", "on", "off"}:
        return _parse_bool(stripped)

    return stripped


def _load_flat_yaml(path: Path) -> dict[str, str | bool]:
    """Load a deliberately tiny flat YAML subset.

    Supported format:
        key: value

    Nested YAML is intentionally rejected for now so config remains simple and
    explicit in the early checkpoints.
    """

    if not path.exists():
        return {}

    values: dict[str, str | bool] = {}

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("-") or raw_line[:1].isspace():
            msg = f"Unsupported nested YAML in {path} at line {line_number}"
            raise ValueError(msg)

        if ":" not in line:
            msg = f"Invalid config line in {path} at line {line_number}: {raw_line!r}"
            raise ValueError(msg)

        key, raw_value = line.split(":", maxsplit=1)
        key = key.strip()

        if not key:
            msg = f"Empty config key in {path} at line {line_number}"
            raise ValueError(msg)

        values[key] = _parse_scalar(raw_value)

    return values


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE pairs from .env without overriding existing environment."""

    if not path.exists():
        return

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line.removeprefix("export ").strip()

        if "=" not in line:
            msg = f"Invalid .env line in {path} at line {line_number}: {raw_line!r}"
            raise ValueError(msg)

        key, raw_value = line.split("=", maxsplit=1)
        key = key.strip()
        value = raw_value.strip().strip("'\"")

        if key and key not in os.environ:
            os.environ[key] = value


def _get_value(
    config: dict[str, Any],
    config_key: str,
    env_key: str,
    default: str | bool,
) -> str | bool:
    return os.getenv(env_key, config.get(config_key, default))


def _get_path(config: dict[str, Any], config_key: str, env_key: str, default: Path) -> Path:
    raw_value = _get_value(config, config_key, env_key, str(default))
    return Path(str(raw_value)).expanduser().resolve()


def _get_config_path() -> Path:
    return Path(os.getenv("PROJECT5_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))).expanduser().resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""

    _load_dotenv(DEFAULT_ENV_PATH)

    config_path = _get_config_path()
    config = _load_flat_yaml(config_path)

    app_mode = AppMode(str(_get_value(config, "app_mode", "PROJECT5_APP_MODE", AppMode.LOCAL)))
    embedding_provider = ProviderMode(
        str(
            _get_value(
                config,
                "embedding_provider",
                "PROJECT5_EMBEDDING_PROVIDER",
                ProviderMode.LOCAL,
            )
        )
    )
    vector_store_provider = ProviderMode(
        str(
            _get_value(
                config,
                "vector_store_provider",
                "PROJECT5_VECTOR_STORE_PROVIDER",
                ProviderMode.LOCAL,
            )
        )
    )
    llm_provider = ProviderMode(
        str(_get_value(config, "llm_provider", "PROJECT5_LLM_PROVIDER", ProviderMode.NONE))
    )

    enable_paid_providers = _parse_bool(
        _get_value(config, "enable_paid_providers", "PROJECT5_ENABLE_PAID_PROVIDERS", False)
    )
    enable_openai = _parse_bool(
        _get_value(config, "enable_openai", "PROJECT5_ENABLE_OPENAI", False)
    )
    enable_pinecone = _parse_bool(
        _get_value(config, "enable_pinecone", "PROJECT5_ENABLE_PINECONE", False)
    )

    return Settings(
        app_name=str(
            _get_value(
                config,
                "app_name",
                "PROJECT5_APP_NAME",
                "AI Decision Intelligence Layer",
            )
        ),
        app_mode=app_mode,
        environment=str(_get_value(config, "environment", "PROJECT5_ENVIRONMENT", "local")),
        project_root=PROJECT_ROOT,
        config_path=config_path,
        data_dir=_get_path(config, "data_dir", "PROJECT5_DATA_DIR", PROJECT_ROOT / "data"),
        generated_data_dir=_get_path(
            config,
            "generated_data_dir",
            "PROJECT5_GENERATED_DATA_DIR",
            PROJECT_ROOT / "data" / "generated",
        ),
        logs_dir=_get_path(config, "logs_dir", "PROJECT5_LOGS_DIR", PROJECT_ROOT / "logs"),
        log_level=str(_get_value(config, "log_level", "PROJECT5_LOG_LEVEL", "INFO")).upper(),
        request_id_header=str(
            _get_value(config, "request_id_header", "PROJECT5_REQUEST_ID_HEADER", "X-Request-ID")
        ),
        embedding_provider=embedding_provider,
        vector_store_provider=vector_store_provider,
        llm_provider=llm_provider,
        enable_paid_providers=enable_paid_providers,
        enable_openai=enable_openai,
        enable_pinecone=enable_pinecone,
    )
