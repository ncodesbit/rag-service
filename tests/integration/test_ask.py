from __future__ import annotations

import json
from typing import Any, cast

import httpx
import pytest

from rag_service.api.app import create_app
from rag_service.api.container import Container
from rag_service.generation.claude import ClaudeAnswerGenerator
from rag_service.jobs.worker import Worker
from tests import fakes
from tests.integration.test_ingestion_flow import ingest_guide

pytestmark = pytest.mark.integration


def parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for frame in raw.split("\n\n"):
        if not frame or frame.startswith(":"):
            continue
        event_line, data_line = frame.split("\n")
        assert event_line.startswith("event: ")
        assert data_line.startswith("data: ")
        events.append((event_line[len("event: ") :], json.loads(data_line[len("data: ") :])))
    return events


async def test_ask_streams_extractive_answer(client: httpx.AsyncClient, worker: Worker) -> None:
    collection_id, _ = await ingest_guide(client, worker)
    response = await client.post(
        f"/v1/collections/{collection_id}/ask",
        json={"question": "What backs the rate limiter?", "stream": True, "k": 2},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = parse_sse(response.text)
    names = [name for name, _ in events]
    assert names[0] == "sources"
    assert names[-1] == "done"
    assert names[1:-1] == ["block_start", "delta", "citation"] * 2
    sources = events[0][1]["sources"]
    assert len(sources) == 2
    assert sources[0]["heading"] == "Deployment > Cache"
    citation = events[3][1]["citation"]
    assert citation["chunk_id"] == sources[0]["chunk_id"]
    assert events[-1][1] == {
        "provider": "extractive",
        "model": None,
        "stop_reason": None,
        "usage": None,
    }


async def test_ask_streams_claude_answer_with_mapped_citations(
    container: Container, worker: Worker
) -> None:
    stream = fakes.FakeStream(
        [
            fakes.message_start(),
            fakes.thinking_block_start(0),
            fakes.thinking_delta(0, "..."),
            fakes.text_block_start(1),
            fakes.text_delta(1, "Redis "),
            fakes.text_block_start(2),
            fakes.search_result_citation(2, 0, "Redis backs the rate limiter."),
            fakes.text_delta(2, "backs the rate limiter."),
            fakes.message_delta("end_turn", output_tokens=12),
            fakes.message_stop(),
        ]
    )
    fake_client = fakes.FakeAnthropic(stream)
    container.generator = ClaudeAnswerGenerator(
        cast("Any", fake_client), model="claude-opus-5-5", effort="medium", max_tokens=16000
    )
    app = create_app(container.settings, container=container)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://t"
    ) as client:
        collection_id, _ = await ingest_guide(client, worker)
        response = await client.post(
            f"/v1/collections/{collection_id}/ask",
            json={"question": "What backs the rate limiter?", "stream": True},
        )
        plain = await client.post(
            f"/v1/collections/{collection_id}/ask",
            json={"question": "What backs the rate limiter?"},
        )

    events = parse_sse(response.text)
    assert [name for name, _ in events] == [
        "sources", "block_start", "delta", "block_start", "citation", "delta", "done",
    ]  # fmt: skip
    sources = events[0][1]["sources"]
    assert events[4][1] == {
        "index": 1,
        "citation": {
            "source_index": 0,
            "chunk_id": sources[0]["chunk_id"],
            "document_id": sources[0]["document_id"],
            "filename": "guide.md",
            "cited_text": "Redis backs the rate limiter.",
        },
    }
    # The retrieved chunks were sent to Claude as search results, in source order.
    sent = fake_client.calls[0]["messages"][0]["content"]
    assert [block["type"] for block in sent[:-1]] == ["search_result"] * len(sources)
    assert sent[0]["content"][0]["text"] == sources[0]["text"]

    body = plain.json()
    assert body["answer"] == "Redis backs the rate limiter."
    assert body["model"] == "claude-opus-5-5"
    assert body["stop_reason"] == "end_turn"
    assert [len(block["citations"]) for block in body["blocks"]] == [0, 1]
