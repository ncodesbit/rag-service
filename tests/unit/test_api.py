"""HTTP-level behaviour that needs no database: envelopes, auth, limits, SSE framing."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any, cast

import anthropic
import fakeredis
import httpx
import httpx2
import pytest
from fastapi import FastAPI

from rag_service.api.app import create_app
from rag_service.api.container import build_container
from rag_service.api.deps import get_collection_service, get_search_service
from rag_service.core.config import Settings
from rag_service.core.errors import NotFoundError
from rag_service.generation.base import AnswerGenerator
from rag_service.generation.claude import ClaudeAnswerGenerator
from rag_service.generation.extractive import ExtractiveAnswerGenerator
from rag_service.retrieval.embedders import HashingEmbedder
from rag_service.retrieval.search import RetrievedChunk
from tests import fakes
from tests.factories import make_chunk

UNREACHABLE_DB = "postgresql+asyncpg://rag:rag@127.0.0.1:1/rag"
KNOWN = uuid.uuid4()


class FakeCollections:
    async def require(self, collection_id: uuid.UUID) -> None:
        if collection_id != KNOWN:
            raise NotFoundError("Collection not found")


class FakeSearch:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self.results = results

    async def search(
        self, collection_id: uuid.UUID, query: str, *, k: int, mode: str
    ) -> list[RetrievedChunk]:
        return self.results[:k]


def build_app(
    *,
    results: list[RetrievedChunk] | None = None,
    generator: AnswerGenerator | None = None,
    with_redis: bool = False,
    **overrides: Any,
) -> FastAPI:
    settings = Settings(database_url=UNREACHABLE_DB, log_level="WARNING", **overrides)
    container = build_container(
        settings,
        embedder=HashingEmbedder(),
        generator=generator or ExtractiveAnswerGenerator(),
        redis=cast("Any", fakeredis.FakeAsyncRedis()) if with_redis else None,
    )
    app = create_app(settings, container=container)
    search = FakeSearch(
        results if results is not None else [make_chunk("Workers use SKIP LOCKED.")]
    )
    app.dependency_overrides[get_collection_service] = FakeCollections
    app.dependency_overrides[get_search_service] = lambda: search
    return app


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=build_app()), base_url="http://test"
    ) as c:
        yield c


def connect(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_healthz_sets_a_request_id(client: httpx.AsyncClient) -> None:
    response = await client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert len(response.headers["X-Request-ID"]) == 32


async def test_incoming_request_id_is_echoed_and_bad_ones_replaced(
    client: httpx.AsyncClient,
) -> None:
    good = await client.get("/healthz", headers={"X-Request-ID": "trace-123"})
    assert good.headers["X-Request-ID"] == "trace-123"
    bad = await client.get("/healthz", headers={"X-Request-ID": "x" * 500})
    assert bad.headers["X-Request-ID"] != "x" * 500


async def test_readyz_reports_failing_database() -> None:
    async with connect(build_app()) as c:
        response = await c.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {
        "status": "error",
        "checks": {"database": "error", "redis": "disabled"},
    }


async def test_unknown_route_uses_error_envelope(client: httpx.AsyncClient) -> None:
    response = await client.get("/v1/nope")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "not_found", "message": "Not Found", "details": None}
    }
    assert "X-Request-ID" in response.headers


async def test_validation_errors_use_error_envelope(client: httpx.AsyncClient) -> None:
    response = await client.post(f"/v1/collections/{KNOWN}/search", json={"query": "", "k": 99})
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert {tuple(d["loc"]) for d in error["details"]} == {("body", "query"), ("body", "k")}


async def test_invalid_uuid_is_a_validation_error(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/collections/not-a-uuid/search", json={"query": "q"})
    assert response.status_code == 422


async def test_service_errors_map_to_status_and_code(client: httpx.AsyncClient) -> None:
    response = await client.post(f"/v1/collections/{uuid.uuid4()}/search", json={"query": "q"})
    assert response.status_code == 404
    assert response.json()["error"] == {
        "code": "not_found",
        "message": "Collection not found",
        "details": None,
    }


async def test_unexpected_exceptions_become_500_envelopes() -> None:
    app = build_app()

    class Broken:
        async def search(self, *_: object, **__: object) -> list[RetrievedChunk]:
            raise RuntimeError("database exploded with secrets")

    app.dependency_overrides[get_search_service] = Broken
    async with connect(app) as c:
        response = await c.post(f"/v1/collections/{KNOWN}/search", json={"query": "q"})
    assert response.status_code == 500
    assert response.json() == {
        "error": {"code": "internal_error", "message": "Internal server error", "details": None}
    }
    assert "X-Request-ID" in response.headers


async def test_api_keys_are_enforced_on_v1_only() -> None:
    async with connect(build_app(api_keys=["right-key"])) as c:
        assert (await c.get("/healthz")).status_code == 200
        missing = await c.post(f"/v1/collections/{KNOWN}/search", json={"query": "q"})
        wrong = await c.post(
            f"/v1/collections/{KNOWN}/search", json={"query": "q"}, headers={"X-API-Key": "nope"}
        )
        right = await c.post(
            f"/v1/collections/{KNOWN}/search",
            json={"query": "q"},
            headers={"X-API-Key": "right-key"},
        )
    assert missing.status_code == wrong.status_code == 401
    assert missing.json()["error"]["code"] == "unauthorized"
    assert right.status_code == 200


async def test_rate_limit_returns_429_with_retry_after() -> None:
    async with connect(build_app(with_redis=True, rate_limit_per_minute=2)) as c:
        statuses = [
            (await c.post(f"/v1/collections/{KNOWN}/search", json={"query": "q"})).status_code
            for _ in range(3)
        ]
        limited = await c.post(f"/v1/collections/{KNOWN}/ask", json={"question": "q"})
    assert statuses == [200, 200, 429]
    assert limited.status_code == 429
    assert limited.json()["error"]["code"] == "rate_limited"
    assert 1 <= int(limited.headers["Retry-After"]) <= 60


async def test_oversized_bodies_are_rejected_before_parsing() -> None:
    async with connect(build_app(max_upload_bytes=1)) as c:
        response = await c.post(
            f"/v1/collections/{KNOWN}/documents",
            files={"file": ("big.txt", b"x" * 100_000, "text/plain")},
        )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_cors_preflight_for_configured_origin() -> None:
    async with connect(build_app(cors_origins=["http://localhost:3000"])) as c:
        response = await c.options(
            "/v1/collections",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-API-Key, Content-Type",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


async def test_search_response_shape(client: httpx.AsyncClient) -> None:
    response = await client.post(
        f"/v1/collections/{KNOWN}/search", json={"query": "locks", "mode": "vector"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "locks"
    assert body["mode"] == "vector"
    assert isinstance(body["took_ms"], float)
    [hit] = body["results"]
    assert set(hit) == {
        "chunk_id", "document_id", "filename", "ordinal", "heading", "text", "score",
        "vector_rank", "keyword_rank",
    }  # fmt: skip


async def test_ask_json_with_extractive_provider(client: httpx.AsyncClient) -> None:
    response = await client.post(
        f"/v1/collections/{KNOWN}/ask", json={"question": "How are jobs claimed?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Workers use SKIP LOCKED."
    assert body["provider"] == "extractive"
    assert body["model"] is None
    assert body["blocks"][0]["citations"][0]["source_index"] == 0
    assert len(body["sources"]) == 1


async def test_ask_without_hits_answers_without_llm() -> None:
    async with connect(build_app(results=[])) as c:
        response = await c.post(f"/v1/collections/{KNOWN}/ask", json={"question": "anything"})
    body = response.json()
    assert body["answer"] == "I couldn't find anything relevant to that in this collection."
    assert body["blocks"] == [{"text": body["answer"], "citations": []}]
    assert body["stop_reason"] is None


def parse_sse(raw: str) -> list[tuple[str, dict[str, Any]]]:
    frames = [f for f in raw.split("\n\n") if f and not f.startswith(":")]
    parsed = []
    for frame in frames:
        event, data = frame.split("\n")
        parsed.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return parsed


async def test_ask_stream_with_claude_generator() -> None:
    source = make_chunk("Leases expire when a worker dies.")
    stream = fakes.FakeStream(
        [
            fakes.message_start(),
            fakes.thinking_block_start(0),
            fakes.text_block_start(1),
            fakes.search_result_citation(1, 0, "Leases expire when a worker dies."),
            fakes.text_delta(1, "The lease expires."),
            fakes.message_delta("end_turn", output_tokens=7),
            fakes.message_stop(),
        ]
    )
    generator = ClaudeAnswerGenerator(
        cast("Any", fakes.FakeAnthropic(stream)),
        model="claude-opus-5-5",
        effort="medium",
        max_tokens=16000,
    )
    async with connect(build_app(results=[source], generator=generator)) as c:
        response = await c.post(
            f"/v1/collections/{KNOWN}/ask",
            json={"question": "What if a worker dies?", "stream": True},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events = parse_sse(response.text)
    assert [name for name, _ in events] == ["sources", "block_start", "citation", "delta", "done"]
    assert events[2][1]["citation"]["chunk_id"] == str(source.chunk_id)
    assert events[-1][1] == {
        "provider": "anthropic",
        "model": "claude-opus-5-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 100, "output_tokens": 7},
    }


async def test_ask_llm_failure_is_502_or_error_event() -> None:
    error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com")
    )
    generator = ClaudeAnswerGenerator(
        cast("Any", fakes.FakeAnthropic(error=error)), model="m", effort="low", max_tokens=10
    )
    async with connect(build_app(generator=generator)) as c:
        plain = await c.post(f"/v1/collections/{KNOWN}/ask", json={"question": "q"})
        streamed = await c.post(
            f"/v1/collections/{KNOWN}/ask", json={"question": "q", "stream": True}
        )

    assert plain.status_code == 502
    assert plain.json()["error"]["code"] == "llm_unavailable"
    assert streamed.status_code == 200
    events = parse_sse(streamed.text)
    assert [name for name, _ in events] == ["sources", "error"]
    assert events[-1][1]["code"] == "llm_unavailable"
