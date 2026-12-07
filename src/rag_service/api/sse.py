"""Server-sent events for streamed answers.

Wire format (see docs/api.md): `event: <name>\\ndata: <single-line JSON>\\n\\n`, with a
`: ping` comment whenever the stream has been idle for the keep-alive interval. Proxies and
load balancers drop connections that look idle; Claude can think for a while before the
first token, so the pings are what keeps long answers alive.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from typing import TYPE_CHECKING, Any, Final

import structlog

from rag_service.core.errors import AppError
from rag_service.generation.base import BlockStart, CitationAdded, Done, TextDelta
from rag_service.schemas.api import CitationOut

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from rag_service.generation.base import AnswerEvent
    from rag_service.schemas.api import SearchHit

logger = structlog.get_logger(__name__)

PING: Final = ": ping\n\n"
SSE_HEADERS: Final = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",  # tell nginx-style proxies not to buffer the stream
}


def sse_message(event: str, data: Any) -> str:
    payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


async def answer_stream(
    sources: list[SearchHit], events: AsyncGenerator[AnswerEvent]
) -> AsyncGenerator[str]:
    """Encode an answer as SSE: `sources`, then block events, then `done` or `error`."""
    yield sse_message("sources", {"sources": [hit.model_dump(mode="json") for hit in sources]})
    try:
        # aclosing: if the client goes away mid-answer, close the upstream generator (and
        # with it the LLM stream) right away instead of whenever it is garbage collected.
        async with contextlib.aclosing(events):
            async for event in events:
                yield encode_event(event)
    except AppError as exc:
        yield sse_message("error", {"code": exc.code, "message": exc.message})
    except Exception:
        logger.exception("ask.stream_failed")
        yield sse_message("error", {"code": "internal_error", "message": "Internal server error"})


def encode_event(event: AnswerEvent) -> str:
    match event:
        case BlockStart(index=index):
            return sse_message("block_start", {"index": index})
        case TextDelta(index=index, text=text):
            return sse_message("delta", {"index": index, "text": text})
        case CitationAdded(index=index, citation=citation):
            payload = CitationOut.model_validate(citation).model_dump(mode="json")
            return sse_message("citation", {"index": index, "citation": payload})
        case Done(usage=usage):
            return sse_message(
                "done",
                {
                    "provider": event.provider,
                    "model": event.model,
                    "stop_reason": event.stop_reason,
                    "usage": (
                        {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens}
                        if usage is not None
                        else None
                    ),
                },
            )


async def _next(iterator: AsyncGenerator[str]) -> str | None:
    try:
        return await anext(iterator)
    except StopAsyncIteration:
        return None


async def with_keepalive(messages: AsyncGenerator[str], interval: float) -> AsyncGenerator[str]:
    """Yield `messages`, inserting a ping comment after every `interval` seconds of silence.

    The pending `anext` is never cancelled by a timeout (that would abort the upstream LLM
    read); it is only cancelled when this generator itself is closed or cancelled, e.g. on
    client disconnect, which then propagates into the upstream stream and closes it.
    """
    pending: asyncio.Task[str | None] | None = None
    try:
        while True:
            if pending is None:
                pending = asyncio.create_task(_next(messages))
            done, _ = await asyncio.wait({pending}, timeout=interval)
            if not done:
                yield PING
                continue
            message = pending.result()
            pending = None
            if message is None:
                return
            yield message
    finally:
        if pending is not None and not pending.done():
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pending
        await messages.aclose()
