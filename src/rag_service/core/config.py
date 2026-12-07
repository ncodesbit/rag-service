"""Application settings, loaded from environment variables (and an optional `.env` file)."""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict
from sqlalchemy.engine import make_url

EMBEDDING_DIMENSIONS = 384
"""Width of the `chunks.embedding` column. Changing it requires a migration."""

CommaList = Annotated[list[str], NoDecode]

AnswerProvider = Literal["anthropic", "extractive"]
EmbedderKind = Literal["fastembed", "hashing"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Runtime -----------------------------------------------------------------
    log_level: str = "INFO"
    log_format: Literal["json", "console"] = "json"

    # --- Storage -----------------------------------------------------------------
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    redis_url: str | None = None

    # --- HTTP API ----------------------------------------------------------------
    api_keys: CommaList = Field(default_factory=list)
    cors_origins: CommaList = Field(default_factory=list)
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    rate_limit_per_minute: int = Field(default=60, ge=1)
    sse_ping_interval_seconds: float = Field(default=15.0, gt=0)

    # --- Ingestion ---------------------------------------------------------------
    chunk_size: int = Field(default=1000, ge=200)
    chunk_overlap: int = Field(default=150, ge=0)
    embedder: EmbedderKind = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_cache_dir: str | None = None

    # --- Retrieval ---------------------------------------------------------------
    retrieval_candidates: int = Field(default=50, ge=1, le=1000)
    rrf_k: int = Field(default=60, ge=1)
    hnsw_ef_search: int = Field(default=100, ge=1, le=1000)

    # --- Answer generation -------------------------------------------------------
    answer_provider: AnswerProvider = "anthropic"
    anthropic_model: str = "claude-opus-5-5"
    answer_effort: Effort = "medium"
    answer_max_tokens: int = Field(default=16000, ge=1)

    # --- Worker / job queue ------------------------------------------------------
    worker_concurrency: int = Field(default=4, ge=1)
    worker_poll_interval_seconds: float = Field(default=5.0, gt=0)
    worker_shutdown_timeout_seconds: float = Field(default=30.0, ge=0)
    job_lease_seconds: float = Field(default=60.0, gt=0)
    job_heartbeat_seconds: float = Field(default=15.0, gt=0)
    job_max_attempts: int = Field(default=5, ge=1)
    job_backoff_base_seconds: float = Field(default=2.0, gt=0)
    job_backoff_max_seconds: float = Field(default=300.0, gt=0)

    @field_validator("api_keys", "cors_origins", mode="before")
    @classmethod
    def _split_comma_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("redis_url", "embedding_cache_dir", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size // 2:
            raise ValueError("CHUNK_OVERLAP must be less than half of CHUNK_SIZE")
        if self.job_heartbeat_seconds >= self.job_lease_seconds:
            raise ValueError("JOB_HEARTBEAT_SECONDS must be shorter than JOB_LEASE_SECONDS")
        if self.job_backoff_base_seconds > self.job_backoff_max_seconds:
            raise ValueError("JOB_BACKOFF_BASE_SECONDS must not exceed JOB_BACKOFF_MAX_SECONDS")
        return self

    @property
    def asyncpg_dsn(self) -> str:
        """`DATABASE_URL` as a plain libpq-style DSN, for raw asyncpg connections (LISTEN)."""
        url = make_url(self.database_url).set(drivername="postgresql")
        return url.render_as_string(hide_password=False)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_keys)


@lru_cache
def get_settings() -> Settings:
    return Settings()
