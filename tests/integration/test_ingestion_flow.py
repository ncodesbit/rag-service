from __future__ import annotations

import uuid

import httpx
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_service.db.models import Chunk, Document, DocumentContent, Job
from rag_service.ingestion.pipeline import IngestionPipeline
from rag_service.jobs.worker import Worker
from rag_service.retrieval.embedders import HashingEmbedder

pytestmark = pytest.mark.integration

GUIDE = b"""# Deployment

The service ships as one container image used by both processes.

## Database

PostgreSQL stores documents, chunks and the job queue. The pgvector extension provides
the embedding column and its HNSW index.

## Cache

Redis backs the rate limiter. Without REDIS_URL the limiter is simply disabled.

# Troubleshooting

If uploads stay pending, check that a worker process is running and can reach the database.
"""


async def create_collection(client: httpx.AsyncClient, name: str = "docs") -> str:
    response = await client.post("/v1/collections", json={"name": name})
    assert response.status_code == 201, response.text
    return str(response.json()["id"])


async def upload(
    client: httpx.AsyncClient, collection_id: str, name: str, data: bytes, content_type: str
) -> httpx.Response:
    return await client.post(
        f"/v1/collections/{collection_id}/documents", files={"file": (name, data, content_type)}
    )


async def ingest_guide(client: httpx.AsyncClient, worker: Worker) -> tuple[str, dict[str, object]]:
    collection_id = await create_collection(client)
    response = await upload(client, collection_id, "guide.md", GUIDE, "text/markdown")
    assert response.status_code == 202, response.text
    accepted = response.json()
    assert accepted["document"]["status"] == "pending"
    assert accepted["job"]["status"] == "queued"
    await worker.run_until_idle()
    return collection_id, accepted


async def test_upload_ingest_and_search_in_every_mode(
    client: httpx.AsyncClient, worker: Worker
) -> None:
    collection_id, accepted = await ingest_guide(client, worker)

    job = (await client.get(f"/v1/jobs/{accepted['job']['id']}")).json()  # type: ignore[index]
    assert job["status"] == "succeeded"
    assert job["attempts"] == 1
    document = (await client.get(f"/v1/documents/{accepted['document']['id']}")).json()  # type: ignore[index]
    assert document["status"] == "ready"
    assert document["chunk_count"] == 4
    collection = (await client.get(f"/v1/collections/{collection_id}")).json()
    assert (collection["document_count"], collection["chunk_count"]) == (1, 4)

    for mode in ("keyword", "vector", "hybrid"):
        response = await client.post(
            f"/v1/collections/{collection_id}/search",
            json={"query": "redis rate limiter", "mode": mode, "k": 3},
        )
        assert response.status_code == 200, response.text
        top = response.json()["results"][0]
        assert top["heading"] == "Deployment > Cache", mode
        assert top["filename"] == "guide.md"
        if mode == "keyword":
            assert (top["keyword_rank"], top["vector_rank"]) == (1, None)
        elif mode == "vector":
            assert (top["keyword_rank"], top["vector_rank"]) == (None, 1)
        else:
            assert (top["keyword_rank"], top["vector_rank"]) == (1, 1)
            assert top["score"] == pytest.approx(2 / 61)


async def test_keyword_search_matches_questions_on_any_term(
    client: httpx.AsyncClient, worker: Worker
) -> None:
    collection_id, _ = await ingest_guide(client, worker)
    response = await client.post(
        f"/v1/collections/{collection_id}/search",
        json={"query": "Which store does the rate limiter use?", "mode": "keyword"},
    )
    headings = [hit["heading"] for hit in response.json()["results"]]
    # "store" and "use" also appear elsewhere; the chunk matching most terms ranks first.
    assert headings[0] == "Deployment > Cache"
    assert sorted(headings[1:]) == ["Deployment", "Deployment > Database"]


RUNBOOK = b"""# Routing

The service routes each request. The service retries, and the service logs every retry.

# Auditing

The service writes an audit trail for every change.

# Isolation

Quarantine mode isolates a node that keeps failing health checks.
"""


async def test_keyword_search_weights_rare_terms_above_repeated_common_ones(
    client: httpx.AsyncClient, worker: Worker
) -> None:
    collection_id = await create_collection(client, "runbook")
    response = await upload(client, collection_id, "runbook.md", RUNBOOK, "text/markdown")
    assert response.status_code == 202, response.text
    await worker.run_until_idle()

    response = await client.post(
        f"/v1/collections/{collection_id}/search",
        json={"query": "service quarantine", "mode": "keyword"},
    )
    hits = response.json()["results"]
    # "service" is in two of three chunks and repeated in one; "quarantine" is in one only.
    # Rarity, not repetition, decides the order.
    assert hits[0]["heading"] == "Isolation"
    assert sorted(hit["heading"] for hit in hits[1:]) == ["Auditing", "Routing"]
    assert hits[0]["score"] > hits[1]["score"] == pytest.approx(hits[2]["score"])


async def test_search_is_scoped_to_the_collection(
    client: httpx.AsyncClient, worker: Worker
) -> None:
    await ingest_guide(client, worker)
    other = await create_collection(client, "empty")
    response = await client.post(f"/v1/collections/{other}/search", json={"query": "redis"})
    assert response.json()["results"] == []


async def test_duplicate_upload_is_rejected(client: httpx.AsyncClient) -> None:
    collection_id = await create_collection(client)
    first = await upload(client, collection_id, "a.md", GUIDE, "text/markdown")
    second = await upload(client, collection_id, "renamed.md", GUIDE, "text/markdown")
    assert second.status_code == 409
    assert second.json()["error"] == {
        "code": "duplicate_document",
        "message": "This file has already been uploaded to the collection",
        "details": {"document_id": first.json()["document"]["id"]},
    }
    # The same bytes are fine in a different collection.
    other = await create_collection(client, "other")
    assert (await upload(client, other, "a.md", GUIDE, "text/markdown")).status_code == 202


async def test_duplicate_collection_name(client: httpx.AsyncClient) -> None:
    await create_collection(client, "same")
    response = await client.post("/v1/collections", json={"name": "same"})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "duplicate_collection"


async def test_upload_validation(client: httpx.AsyncClient) -> None:
    collection_id = await create_collection(client)
    unsupported = await upload(client, collection_id, "photo.png", b"\x89PNG", "image/png")
    assert unsupported.status_code == 415
    assert unsupported.json()["error"]["code"] == "unsupported_media_type"
    empty = await upload(client, collection_id, "empty.txt", b"", "text/plain")
    assert empty.status_code == 422
    missing = await upload(client, str(uuid.uuid4()), "a.txt", b"hi", "text/plain")
    assert missing.status_code == 404


async def test_unreadable_document_fails_without_retrying(
    client: httpx.AsyncClient, worker: Worker
) -> None:
    collection_id = await create_collection(client)
    response = await upload(
        client, collection_id, "broken.pdf", b"%PDF-1.7 garbage", "application/pdf"
    )
    accepted = response.json()
    await worker.run_until_idle()

    job = (await client.get(f"/v1/jobs/{accepted['job']['id']}")).json()
    assert (job["status"], job["attempts"]) == ("failed", 1)
    document = (await client.get(f"/v1/documents/{accepted['document']['id']}")).json()
    assert document["status"] == "failed"
    assert document["error"]


async def test_reingesting_replaces_chunks(
    client: httpx.AsyncClient, worker: Worker, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    _, accepted = await ingest_guide(client, worker)
    document_id = uuid.UUID(accepted["document"]["id"])  # type: ignore[index]
    pipeline = IngestionPipeline(
        sessionmaker, HashingEmbedder(), chunk_size=1000, chunk_overlap=150, embed_batch_size=8
    )
    assert await pipeline.ingest(document_id) == 4
    assert await pipeline.ingest(document_id) == 4
    async with sessionmaker() as session:
        ordinals = (
            await session.scalars(
                select(Chunk.ordinal)
                .where(Chunk.document_id == document_id)
                .order_by(Chunk.ordinal)
            )
        ).all()
    assert ordinals == [0, 1, 2, 3]
    assert await pipeline.ingest(uuid.uuid4()) is None  # deleted/unknown documents are a no-op


async def test_listing_is_newest_first(client: httpx.AsyncClient) -> None:
    first = await create_collection(client, "first")
    second = await create_collection(client, "second")
    items = (await client.get("/v1/collections")).json()["items"]
    assert [item["id"] for item in items] == [second, first]

    await upload(client, first, "one.txt", b"one", "text/plain")
    await upload(client, first, "two.txt", b"two", "text/plain")
    documents = (await client.get(f"/v1/collections/{first}/documents")).json()["items"]
    assert [d["filename"] for d in documents] == ["two.txt", "one.txt"]


async def test_deleting_a_collection_cascades(
    client: httpx.AsyncClient, worker: Worker, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    collection_id, _ = await ingest_guide(client, worker)
    assert (await client.delete(f"/v1/collections/{collection_id}")).status_code == 204
    assert (await client.get(f"/v1/collections/{collection_id}")).status_code == 404
    assert (await client.delete(f"/v1/collections/{collection_id}")).status_code == 404

    async with sessionmaker() as session:
        for model in (Document, DocumentContent, Chunk, Job):
            assert await session.scalar(select(func.count()).select_from(model)) == 0, model


async def test_deleting_a_document_removes_its_chunks(
    client: httpx.AsyncClient, worker: Worker, sessionmaker: async_sessionmaker[AsyncSession]
) -> None:
    _, accepted = await ingest_guide(client, worker)
    document_id = accepted["document"]["id"]  # type: ignore[index]
    assert (await client.delete(f"/v1/documents/{document_id}")).status_code == 204
    assert (await client.get(f"/v1/documents/{document_id}")).status_code == 404
    async with sessionmaker() as session:
        assert await session.scalar(select(func.count()).select_from(Chunk)) == 0
        assert await session.scalar(select(func.count()).select_from(Job)) == 0
