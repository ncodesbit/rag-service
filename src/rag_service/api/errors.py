"""The error envelope, applied to every non-2xx response."""

from __future__ import annotations

from http import HTTPStatus
from typing import TYPE_CHECKING, Any, cast

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_service.core.errors import AppError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fastapi import FastAPI, Request

_CODES_BY_STATUS = {
    400: "bad_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    502: "llm_unavailable",
}


def error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "details": details}},
        headers=headers,
    )


# Starlette types every handler as (Request, Exception); each one below is registered for
# a single exception class, so the casts are exact.


async def _app_error(_: Request, exc: Exception) -> JSONResponse:
    error = cast("AppError", exc)
    return error_response(
        error.status_code, error.code, error.message, details=error.details, headers=error.headers
    )


async def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    # Only the stable, JSON-safe parts of pydantic's errors ("ctx" can hold exceptions,
    # "input" can echo large or sensitive payloads).
    details = [
        {"loc": list(error.get("loc", ())), "msg": error.get("msg", ""), "type": error.get("type")}
        for error in cast("RequestValidationError", exc).errors()
    ]
    return error_response(422, "validation_error", "Request validation failed", details=details)


async def _http_error(_: Request, exc: Exception) -> JSONResponse:
    error = cast("StarletteHTTPException", exc)
    code = _CODES_BY_STATUS.get(error.status_code, "http_error")
    message = (
        error.detail if isinstance(error.detail, str) else HTTPStatus(error.status_code).phrase
    )
    return error_response(error.status_code, code, message, headers=error.headers)


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    # Unexpected exceptions are turned into a 500 envelope by RequestContextMiddleware,
    # which also attaches the request ID to that response.
