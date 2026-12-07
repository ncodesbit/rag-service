"""Request and response models for the HTTP API (contract: docs/api.md)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SearchMode = Literal["hybrid", "vector", "keyword"]
DocumentStatusName = Literal["pending", "processing", "ready", "failed"]
JobStatusName = Literal["queued", "running", "succeeded", "failed"]


class _Model(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# --- Errors --------------------------------------------------------------------------


class ErrorBody(_Model):
    code: str
    message: str
    details: Any = None


class ErrorResponse(_Model):
    error: ErrorBody


# --- Health ----------------------------------------------------------------------------


class HealthResponse(_Model):
    status: Literal["ok"] = "ok"


class ReadinessResponse(_Model):
    status: Literal["ok", "error"]
    checks: dict[str, Literal["ok", "error", "disabled"]]


# --- Collections -----------------------------------------------------------------------


class CollectionCreate(_Model):
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)
    description: str | None = Field(default=None, max_length=500)


class CollectionOut(_Model):
    id: uuid.UUID
    name: str
    description: str | None
    document_count: int
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class CollectionList(_Model):
    items: list[CollectionOut]


# --- Documents and jobs ----------------------------------------------------------------


class DocumentOut(_Model):
    id: uuid.UUID
    collection_id: uuid.UUID
    filename: str
    content_type: str
    size_bytes: int
    sha256: str
    status: DocumentStatusName
    error: str | None
    chunk_count: int
    created_at: datetime
    updated_at: datetime


class DocumentList(_Model):
    items: list[DocumentOut]


class JobOut(_Model):
    id: uuid.UUID
    kind: Literal["ingest_document"]
    status: JobStatusName
    attempts: int
    max_attempts: int
    last_error: str | None
    document_id: uuid.UUID | None
    run_after: datetime
    created_at: datetime
    updated_at: datetime


class UploadAccepted(_Model):
    document: DocumentOut
    job: JobOut


# --- Search ----------------------------------------------------------------------------


class SearchRequest(_Model):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=8, ge=1, le=50)
    mode: SearchMode = "hybrid"


class SearchHit(_Model):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    ordinal: int
    heading: str | None
    text: str
    score: float
    vector_rank: int | None
    keyword_rank: int | None


class SearchResponse(_Model):
    query: str
    mode: SearchMode
    results: list[SearchHit]
    took_ms: float


# --- Ask -------------------------------------------------------------------------------


class AskRequest(_Model):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=6, ge=1, le=20)
    mode: SearchMode = "hybrid"
    stream: bool = False


class CitationOut(_Model):
    source_index: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    cited_text: str


class AnswerBlock(_Model):
    text: str
    citations: list[CitationOut]


class UsageOut(_Model):
    input_tokens: int
    output_tokens: int


class AskResponse(_Model):
    answer: str
    blocks: list[AnswerBlock]
    sources: list[SearchHit]
    provider: str
    model: str | None
    stop_reason: str | None
