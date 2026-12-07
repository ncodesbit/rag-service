from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncGenerator

import pytest

from rag_service.api.sse import PING, answer_stream, sse_message, with_keepalive
from rag_service.core.errors import LLMUnavailableError
from rag_service.generation.base import (
    AnswerEvent,
    BlockStart,
    Citation,
    CitationAdded,
    Done,
    TextDelta,
    Usage,
)
from rag_service.schemas.api import SearchHit
from tests.factories import make_chunk


def parse(raw: str) -> list[tuple[str, dict[str, object]]]:
    messages = []
    for frame in raw.split("\n\n"):
        if not frame or frame.startswith(":"):
            continue
        event_line, data_line = frame.split("\n")
        messages.append(
            (event_line.removeprefix("event: "), json.loads(data_line.removeprefix("data: ")))
        )
    return messages


def test_sse_message_is_single_line_json() -> None:
    message = sse_message("delta", {"index": 0, "text": "line one\nline two"})
    assert message == 'event: delta\ndata: {"index":0,"text":"line one\\nline two"}\n\n'


async def _events(
    *items: AnswerEvent, error: Exception | None = None
) -> AsyncGenerator[AnswerEvent]:
    for item in items:
        yield item
    if error is not None:
        raise error


async def test_answer_stream_order_and_shapes() -> None:
    chunk = make_chunk("cited text")
    hit = SearchHit.model_validate(chunk)
    citation = Citation(
        source_index=0,
        chunk_id=chunk.chunk_id,
        document_id=chunk.document_id,
        filename=chunk.filename,
        cited_text="cited text",
    )
    stream = answer_stream(
        [hit],
        _events(
            BlockStart(index=0),
            TextDelta(index=0, text="Answer"),
            CitationAdded(index=0, citation=citation),
            Done(
                provider="anthropic",
                model="claude-opus-5-5",
                stop_reason="end_turn",
                usage=Usage(10, 2),
            ),
        ),
    )
    messages = parse("".join([m async for m in stream]))

    assert [name for name, _ in messages] == ["sources", "block_start", "delta", "citation", "done"]
    assert messages[0][1]["sources"] == [hit.model_dump(mode="json")]
    assert messages[3][1] == {
        "index": 0,
        "citation": {
            "source_index": 0,
            "chunk_id": str(chunk.chunk_id),
            "document_id": str(chunk.document_id),
            "filename": chunk.filename,
            "cited_text": "cited text",
        },
    }
    assert messages[4][1] == {
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 2},
    }


async def test_generator_failure_becomes_terminal_error_event() -> None:
    stream = answer_stream(
        [],
        _events(BlockStart(index=0), error=LLMUnavailableError("Could not reach the Claude API")),
    )
    messages = parse("".join([m async for m in stream]))
    assert [name for name, _ in messages] == ["sources", "block_start", "error"]
    assert messages[-1][1] == {
        "code": "llm_unavailable",
        "message": "Could not reach the Claude API",
    }


async def test_unexpected_failure_is_reported_without_details() -> None:
    stream = answer_stream([], _events(error=RuntimeError("secret internals")))
    messages = parse("".join([m async for m in stream]))
    assert messages[-1] == ("error", {"code": "internal_error", "message": "Internal server error"})


async def test_keepalive_pings_while_upstream_is_idle() -> None:
    async def slow() -> AsyncGenerator[str]:
        yield "first"
        await asyncio.sleep(0.12)
        yield "second"

    received = [m async for m in with_keepalive(slow(), interval=0.05)]
    assert received[0] == "first"
    assert received[-1] == "second"
    assert received.count(PING) >= 1


async def test_cancelling_the_response_closes_the_upstream_generator() -> None:
    closed = asyncio.Event()

    async def upstream() -> AsyncGenerator[str]:
        try:
            yield "sources"
            await asyncio.Event().wait()
            yield "never"
        finally:
            closed.set()

    received: list[str] = []

    async def consume() -> None:
        async for message in with_keepalive(upstream(), interval=10):
            received.append(message)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.02)
    task.cancel()  # Starlette cancels the response task when the client disconnects
    with pytest.raises(asyncio.CancelledError):
        await task
    assert received == ["sources"]
    assert closed.is_set()


def test_search_hit_ids_serialise_as_strings() -> None:
    hit = SearchHit.model_validate(make_chunk())
    assert isinstance(hit.model_dump(mode="json")["chunk_id"], str)
    uuid.UUID(hit.model_dump(mode="json")["chunk_id"])
