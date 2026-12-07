"""Search and question answering over a collection."""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from rag_service.api.deps import (
    AnswerServiceDep,
    CollectionServiceDep,
    SearchServiceDep,
    SessionDep,
    SettingsDep,
    enforce_rate_limit,
)
from rag_service.api.sse import SSE_HEADERS, answer_stream, with_keepalive
from rag_service.schemas.api import (
    AnswerBlock,
    AskRequest,
    AskResponse,
    CitationOut,
    SearchHit,
    SearchRequest,
    SearchResponse,
)

router = APIRouter(
    prefix="/collections/{collection_id}",
    tags=["query"],
    dependencies=[Depends(enforce_rate_limit)],
)

_SSE_RESPONSE: dict[int | str, dict[str, Any]] = {
    200: {
        "content": {"text/event-stream": {}},
        "description": "JSON answer, or an SSE stream when `stream` is true (see docs/api.md)",
    }
}


@router.post("/search", response_model=SearchResponse)
async def search(
    collection_id: uuid.UUID,
    body: SearchRequest,
    collections: CollectionServiceDep,
    retrieval: SearchServiceDep,
) -> SearchResponse:
    await collections.require(collection_id)
    started = time.perf_counter()
    results = await retrieval.search(collection_id, body.query, k=body.k, mode=body.mode)
    took_ms = round((time.perf_counter() - started) * 1000, 2)
    return SearchResponse(
        query=body.query,
        mode=body.mode,
        results=[SearchHit.model_validate(chunk) for chunk in results],
        took_ms=took_ms,
    )


@router.post("/ask", response_model=AskResponse, responses=_SSE_RESPONSE)
async def ask(
    collection_id: uuid.UUID,
    body: AskRequest,
    session: SessionDep,
    collections: CollectionServiceDep,
    retrieval: SearchServiceDep,
    answers: AnswerServiceDep,
    settings: SettingsDep,
) -> AskResponse | StreamingResponse:
    await collections.require(collection_id)
    sources = await retrieval.search(collection_id, body.question, k=body.k, mode=body.mode)
    # Retrieval is done: return the connection to the pool before a possibly long generation.
    await session.close()
    hits = [SearchHit.model_validate(chunk) for chunk in sources]

    if body.stream:
        events = answer_stream(hits, answers.stream(body.question, sources))
        return StreamingResponse(
            with_keepalive(events, settings.sse_ping_interval_seconds),
            media_type="text/event-stream",
            headers=SSE_HEADERS,
        )

    collected = await answers.answer(body.question, sources)
    return AskResponse(
        answer=collected.answer,
        blocks=[
            AnswerBlock(
                text=block.text,
                citations=[CitationOut.model_validate(c) for c in block.citations],
            )
            for block in collected.blocks
        ],
        sources=hits,
        provider=collected.provider,
        model=collected.model,
        stop_reason=collected.stop_reason,
    )
