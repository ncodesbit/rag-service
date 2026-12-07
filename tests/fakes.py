"""Test doubles for the Anthropic client, shaped like the SDK's streaming surface."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace
from typing import Any

from anthropic.types.beta import (
    BetaRawContentBlockDeltaEvent,
    BetaRawContentBlockStartEvent,
    BetaRawContentBlockStopEvent,
    BetaRawMessageDeltaEvent,
    BetaRawMessageStartEvent,
    BetaRawMessageStopEvent,
)


class FakeStream:
    def __init__(self, events: Sequence[object], *, hang: bool = False) -> None:
        self._events = events
        self._hang = hang
        self.closed = False

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.closed = True

    def __aiter__(self) -> AsyncIterator[object]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[object]:
        for event in self._events:
            await asyncio.sleep(0)
            yield event
        if self._hang:
            await asyncio.Event().wait()  # an upstream that never finishes


class _FailingStream:
    def __init__(self, error: Exception) -> None:
        self._error = error

    async def __aenter__(self) -> FakeStream:
        raise self._error  # the SDK sends the request when the stream is entered

    async def __aexit__(self, *_exc: object) -> None:
        return None


class FakeAnthropic:
    """Records `beta.messages.stream(...)` calls and replays canned events or an error."""

    def __init__(self, stream: FakeStream | None = None, *, error: Exception | None = None) -> None:
        self.stream = stream or FakeStream([])
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))
        self.closed = False

    def _stream(self, **kwargs: Any) -> FakeStream | _FailingStream:
        self.calls.append(kwargs)
        if self.error is not None:
            return _FailingStream(self.error)
        return self.stream

    async def close(self) -> None:
        self.closed = True


# --- SDK event builders (real SDK models, validated from wire-format dicts) ----------


def message_start(model: str = "claude-opus-5-5", input_tokens: int = 100) -> object:
    return BetaRawMessageStartEvent.model_validate(
        {
            "type": "message_start",
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 1},
            },
        }
    )


def block_start(index: int, block: dict[str, Any]) -> object:
    return BetaRawContentBlockStartEvent.model_validate(
        {"type": "content_block_start", "index": index, "content_block": block}
    )


def text_block_start(index: int) -> object:
    return block_start(index, {"type": "text", "text": "", "citations": None})


def thinking_block_start(index: int) -> object:
    return block_start(index, {"type": "thinking", "thinking": "", "signature": ""})


def fallback_block_start(index: int, from_model: str, to_model: str) -> object:
    return block_start(
        index,
        {
            "type": "fallback",
            "from": {"model": from_model},
            "to": {"model": to_model},
            "trigger": {"type": "refusal", "category": "cyber"},
        },
    )


def delta(index: int, payload: dict[str, Any]) -> object:
    return BetaRawContentBlockDeltaEvent.model_validate(
        {"type": "content_block_delta", "index": index, "delta": payload}
    )


def text_delta(index: int, text: str) -> object:
    return delta(index, {"type": "text_delta", "text": text})


def thinking_delta(index: int, text: str) -> object:
    return delta(index, {"type": "thinking_delta", "thinking": text})


def search_result_citation(index: int, search_result_index: int, cited_text: str) -> object:
    return delta(
        index,
        {
            "type": "citations_delta",
            "citation": {
                "type": "search_result_location",
                "cited_text": cited_text,
                "search_result_index": search_result_index,
                "source": "doc#0",
                "title": "doc",
                "start_block_index": 0,
                "end_block_index": 1,
            },
        },
    )


def block_stop(index: int) -> object:
    return BetaRawContentBlockStopEvent.model_validate(
        {"type": "content_block_stop", "index": index}
    )


def message_delta(stop_reason: str | None, output_tokens: int) -> object:
    return BetaRawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        }
    )


def message_stop() -> object:
    return BetaRawMessageStopEvent.model_validate({"type": "message_stop"})
