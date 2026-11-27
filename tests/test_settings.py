from pathlib import Path

import pytest

from project5_ai.config.settings import AppMode, ProviderMode, get_settings


@pytest.fixture(autouse=True)
def clear_settings_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()

    for key in list(__import__("os").environ):
        if key.startswith("PROJECT5_"):
            monkeypatch.delenv(key, raising=False)

    yield

    get_settings.cache_clear()


def test_settings_load_local_defaults() -> None:
    settings = get_settings()

    assert settings.app_name == "AI Decision Intelligence Layer"
    assert settings.app_mode is AppMode.LOCAL
    assert settings.environment == "local"

    assert settings.embedding_provider is ProviderMode.LOCAL
    assert settings.vector_store_provider is ProviderMode.LOCAL
    assert settings.llm_provider is ProviderMode.NONE

    assert settings.enable_paid_providers is False
    assert settings.enable_openai is False
    assert settings.enable_pinecone is False


def test_settings_paths_resolve_inside_project() -> None:
    settings = get_settings()

    assert settings.project_root.exists()
    assert settings.config_path == settings.project_root / "config" / "local.yaml"
    assert settings.data_dir == settings.project_root / "data"
    assert settings.generated_data_dir == settings.project_root / "data" / "generated"
    assert settings.logs_dir == settings.project_root / "logs"


def test_environment_overrides_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT5_APP_NAME", "Override Name")
    monkeypatch.setenv("PROJECT5_LOG_LEVEL", "debug")
    monkeypatch.setenv("PROJECT5_ENABLE_OPENAI", "true")

    settings = get_settings()

    assert settings.app_name == "Override Name"
    assert settings.log_level == "DEBUG"
    assert settings.enable_openai is True


def test_invalid_provider_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT5_LLM_PROVIDER", "mystery-ai")

    with pytest.raises(ValueError):
        get_settings()


def test_custom_config_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom_config = tmp_path / "custom.yaml"
    custom_config.write_text(
        "\n".join(
            [
                'app_name: "Custom Local Decision Layer"',
                "app_mode: test",
                "environment: test",
                "llm_provider: none",
                "enable_paid_providers: false",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setenv("PROJECT5_CONFIG_PATH", str(custom_config))

    settings = get_settings()

    assert settings.app_name == "Custom Local Decision Layer"
    assert settings.app_mode is AppMode.TEST
    assert settings.environment == "test"
