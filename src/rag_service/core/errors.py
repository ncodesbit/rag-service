"""Application errors.

Services raise these; the API layer turns them into the shared error envelope
`{"error": {"code", "message", "details"}}` with the matching HTTP status.
"""

from __future__ import annotations

from typing import Any, ClassVar


class AppError(Exception):
    code: ClassVar[str] = "internal_error"
    status_code: ClassVar[int] = 500

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        self.headers = headers or {}


class NotFoundError(AppError):
    code = "not_found"
    status_code = 404


class UnauthorizedError(AppError):
    code = "unauthorized"
    status_code = 401


class ValidationFailedError(AppError):
    code = "validation_error"
    status_code = 422


class DuplicateCollectionError(AppError):
    code = "duplicate_collection"
    status_code = 409


class DuplicateDocumentError(AppError):
    code = "duplicate_document"
    status_code = 409

    def __init__(self, document_id: str) -> None:
        super().__init__(
            "This file has already been uploaded to the collection",
            details={"document_id": document_id},
        )


class UnsupportedMediaTypeError(AppError):
    code = "unsupported_media_type"
    status_code = 415


class PayloadTooLargeError(AppError):
    code = "payload_too_large"
    status_code = 413


class RateLimitedError(AppError):
    code = "rate_limited"
    status_code = 429

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            "Rate limit exceeded, retry later",
            details={"retry_after_seconds": retry_after_seconds},
            headers={"Retry-After": str(retry_after_seconds)},
        )


class LLMUnavailableError(AppError):
    code = "llm_unavailable"
    status_code = 502
