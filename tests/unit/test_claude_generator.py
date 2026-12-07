from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest

from rag_service.core.errors import LLMUnavailableError
from rag_service.generation.base import (
    AnswerEvent,
    BlockStart,
    CitationAdded,
    Done,
    TextDelta,
    Usage,
)
from rag_service.generation.claude import (
    CREDENTIALS_HINT,
    SERVER_SIDE_FALLBACK_BETA,
    SYSTEM_PROMPT,
    ClaudeAnswerGenerator,
    StreamTranslator,
)
from tests import fakes
from tests.factories import make_chunk

SOURCES = [
    make_chunk("Workers claim jobs with SKIP LOCKED.", filename="queue.md", ordinal=3),
    make_chunk("Leases expire when a worker dies.", filename="leases.md", ordinal=0),
]


def generator(client: fakes.FakeAnthropic) -> ClaudeAnswerGenerator:
    return ClaudeAnswerGenerator(
        cast("anthropic.AsyncAnthropic", client),
        model="claude-opus-5-5",
        effort="medium",
        max_tokens=16000,
    )


async def collect(gen: ClaudeAnswerGenerator, question: str = "How?") -> list[AnswerEvent]:
    return [event async for event in gen.stream(question, SOURCES)]


async def test_translates_text_and_citations_and_skips_thinking() -> None:
    stream = fakes.FakeStream(
        [
            fakes.message_start(input_tokens=120),
            fakes.thinking_block_start(0),
            fakes.thinking_delta(0, "considering the sources"),
            fakes.block_stop(0),
            fakes.text_block_start(1),
            fakes.text_delta(1, "Jobs are claimed "),
            fakes.block_stop(1),
            fakes.text_block_start(2),
            fakes.search_result_citation(2, 0, "Workers claim jobs with SKIP LOCKED."),
            fakes.text_delta(2, "with SKIP LOCKED."),
            fakes.block_stop(2),
            SimpleNamespace(type="text", text="ignored helper event"),
            fakes.message_delta("end_turn", output_tokens=42),
            fakes.message_stop(),
        ]
    )
    events = await collect(generator(fakes.FakeAnthropic(stream)))

    citation_event = events[3]
    assert isinstance(citation_event, CitationAdded)
    assert events == [
        BlockStart(index=0),
        TextDelta(index=0, text="Jobs are claimed "),
        BlockStart(index=1),
        citation_event,
        TextDelta(index=1, text="with SKIP LOCKED."),
        Done(
            provider="anthropic",
            model="claude-opus-5-5",
            stop_reason="end_turn",
            usage=Usage(input_tokens=120, output_tokens=42),
        ),
    ]
    citation = citation_event.citation
    assert citation_event.index == 1
    assert citation.source_index == 0
    assert citation.chunk_id == SOURCES[0].chunk_id
    assert citation.document_id == SOURCES[0].document_id
    assert citation.filename == "queue.md"
    assert citation.cited_text == "Workers claim jobs with SKIP LOCKED."
    assert stream.closed


async def test_request_uses_search_results_fallbacks_and_effort() -> None:
    client = fakes.FakeAnthropic(fakes.FakeStream([fakes.message_start()]))
    await collect(generator(client), question="What happens when a worker dies?")

    [call] = client.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 16000
    assert call["betas"] == [SERVER_SIDE_FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "medium"}
    assert call["system"] == SYSTEM_PROMPT
    for forbidden in ("temperature", "top_p", "top_k", "thinking"):
        assert forbidden not in call

    [message] = call["messages"]
    assert message["role"] == "user"
    *results, question = message["content"]
    assert question == {"type": "text", "text": "What happens when a worker dies?"}
    assert results[0] == {
        "type": "search_result",
        "source": "queue.md#3",
        "title": "queue.md",
        "content": [{"type": "text", "text": "Workers claim jobs with SKIP LOCKED."}],
        "citations": {"enabled": True},
    }
    assert [r["title"] for r in results] == ["queue.md", "leases.md"]


def test_fallback_block_updates_the_reported_model() -> None:
    translator = StreamTranslator(SOURCES, model="claude-opus-5-5")
    translator.feed(fakes.message_start(model="claude-opus-5-5"))
    assert (
        translator.feed(fakes.fallback_block_start(0, "claude-opus-5-5", "claude-opus-4-8")) == []
    )
    assert translator.feed(fakes.text_block_start(1)) == [BlockStart(index=0)]
    translator.feed(fakes.message_delta("end_turn", output_tokens=5))
    assert translator.finish().model == "claude-opus-4-8"


def test_refusal_is_reported_as_stop_reason() -> None:
    translator = StreamTranslator(SOURCES, model="claude-opus-5-5")
    translator.feed(fakes.message_start())
    translator.feed(fakes.message_delta("refusal", output_tokens=0))
    done = translator.finish()
    assert done.stop_reason == "refusal"
    assert done.usage == Usage(input_tokens=100, output_tokens=0)


def test_out_of_range_and_foreign_citations_are_dropped() -> None:
    translator = StreamTranslator(SOURCES, model="claude-opus-5-5")
    translator.feed(fakes.text_block_start(0))
    assert translator.feed(fakes.search_result_citation(0, 7, "nope")) == []
    char_citation = fakes.delta(
        0,
        {
            "type": "citations_delta",
            "citation": {
                "type": "char_location",
                "cited_text": "x",
                "document_index": 0,
                "document_title": None,
                "start_char_index": 0,
                "end_char_index": 1,
            },
        },
    )
    assert translator.feed(char_citation) == []


def test_deltas_for_unknown_blocks_are_ignored() -> None:
    translator = StreamTranslator(SOURCES, model="claude-opus-5-5")
    assert translator.feed(fakes.text_delta(5, "orphan")) == []


def test_no_usage_when_stream_carried_none() -> None:
    assert StreamTranslator(SOURCES, model="m").finish().usage is None


def _response(status: int) -> httpx2.Response:
    return httpx2.Response(
        status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            anthropic.AuthenticationError("bad key", response=_response(401), body=None),
            CREDENTIALS_HINT,
        ),
        (
            anthropic.PermissionDeniedError("denied", response=_response(403), body=None),
            CREDENTIALS_HINT,
        ),
        (anthropic.RateLimitError("slow down", response=_response(429), body=None), "rate limit"),
        (anthropic.InternalServerError("boom", response=_response(500), body=None), "HTTP 500"),
        (
            anthropic.APIConnectionError(
                request=httpx2.Request("POST", "https://api.anthropic.com")
            ),
            "Could not reach",
        ),
        (anthropic.CredentialsError("no profile"), CREDENTIALS_HINT),
        (
            TypeError('"Could not resolve authentication method. Expected one of api_key"'),
            CREDENTIALS_HINT,
        ),
    ],
)
async def test_sdk_errors_map_to_llm_unavailable(error: Exception, message: str) -> None:
    client = fakes.FakeAnthropic(error=error)
    with pytest.raises(LLMUnavailableError) as raised:
        await collect(generator(client))
    assert message in raised.value.message
    assert raised.value.code == "llm_unavailable"
    assert raised.value.status_code == 502


async def test_unrelated_type_errors_propagate() -> None:
    client = fakes.FakeAnthropic(error=TypeError("a genuine bug"))
    with pytest.raises(TypeError, match="genuine bug"):
        await collect(generator(client))


async def test_closing_the_answer_stream_closes_the_upstream_stream() -> None:
    stream = fakes.FakeStream([fakes.message_start(), fakes.text_block_start(0)], hang=True)
    events = generator(fakes.FakeAnthropic(stream)).stream("How?", SOURCES)
    assert await anext(events) == BlockStart(index=0)
    pending = asyncio.ensure_future(anext(events))
    await asyncio.sleep(0.01)
    pending.cancel()  # what a client disconnect does to the response task
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert stream.closed


async def test_client_is_created_lazily_and_closed() -> None:
    client = fakes.FakeAnthropic()
    gen = generator(client)
    await gen.aclose()
    assert client.closed
    lazy: Any = ClaudeAnswerGenerator(model="m", effort="low", max_tokens=10)
    await lazy.aclose()  # nothing was created, nothing to close
