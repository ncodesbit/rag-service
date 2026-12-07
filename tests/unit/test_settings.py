from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_service.core.config import Settings


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory) -> None:
    # Ignore any developer .env file and ambient variables.
    monkeypatch.chdir(tmp_path)  # type: ignore[arg-type]
    for name in ("API_KEYS", "CORS_ORIGINS", "REDIS_URL", "DATABASE_URL", "CHUNK_SIZE"):
        monkeypatch.delenv(name, raising=False)


def test_defaults() -> None:
    settings = Settings()
    assert settings.answer_provider == "anthropic"
    assert settings.anthropic_model == "claude-opus-5-5"
    assert settings.answer_effort == "medium"
    assert settings.embedder == "fastembed"
    assert settings.max_upload_bytes == 20 * 1024 * 1024
    assert settings.redis_url is None
    assert settings.api_keys == []
    assert not settings.auth_enabled


def test_comma_separated_lists(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEYS", " key-one, key-two ,,")
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000,https://app.example.com")
    settings = Settings()
    assert settings.api_keys == ["key-one", "key-two"]
    assert settings.cors_origins == ["http://localhost:3000", "https://app.example.com"]
    assert settings.auth_enabled


def test_blank_redis_url_means_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "  ")
    assert Settings().redis_url is None


def test_asyncpg_dsn_drops_the_driver_suffix() -> None:
    settings = Settings(database_url="postgresql+asyncpg://user:pw@db:5432/rag")
    assert settings.asyncpg_dsn == "postgresql://user:pw@db:5432/rag"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chunk_size": 400, "chunk_overlap": 200}, "CHUNK_OVERLAP"),
        ({"job_lease_seconds": 10, "job_heartbeat_seconds": 10}, "JOB_HEARTBEAT_SECONDS"),
        ({"job_backoff_base_seconds": 10, "job_backoff_max_seconds": 5}, "JOB_BACKOFF_BASE"),
        ({"answer_effort": "extreme"}, "answer_effort"),
        ({"answer_provider": "openai"}, "answer_provider"),
    ],
)
def test_invalid_combinations_are_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(**overrides)  # type: ignore[arg-type]
