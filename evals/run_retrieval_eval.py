"""Retrieval evaluation on BEIR SciFact.

Ingests the SciFact corpus through the service's own path (upload, ingestion job, chunking,
embedding), runs every test query in keyword, vector and hybrid mode, and reports
document-level Recall@5, Recall@10, MRR@10 and nDCG@10 plus per-query search latency.
Before timing, the tables are analyzed and every mode runs a short untimed warm-up.

Chunks are mapped back to the corpus document they came from and de-duplicated before
scoring, so the numbers are comparable in kind (not necessarily in value) to the
document-level results BEIR publishes.

Dataset: SciFact (Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020),
as packaged by BEIR (Thakur et al., NeurIPS 2021 Datasets and Benchmarks track).
License: CC BY-NC 2.0. The archive is downloaded to evals/.cache/, which is not committed.

The database must be migrated (`make migrate`). Settings come from the environment like the
service's, so EMBEDDER/EMBEDDING_MODEL select the embedder. Ingestion jobs go through the
normal queue: a running worker process will share the work, so give it the same settings.

Usage:
    make eval
    uv run python evals/run_retrieval_eval.py --limit-queries 50 --max-docs 1000
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import shutil
import statistics
import time
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

from sqlalchemy import func, select, text

from rag_service.core.config import Settings
from rag_service.core.db import create_engine, create_sessionmaker
from rag_service.core.errors import DuplicateDocumentError
from rag_service.core.logging import configure_logging
from rag_service.db.models import Chunk, Document, DocumentStatus
from rag_service.evaluation.metrics import dedupe, mrr_at_k, ndcg_at_k, recall_at_k
from rag_service.retrieval.embedders import build_embedder
from rag_service.retrieval.search import SearchMode, SearchService, VectorSearchTuning
from rag_service.services.collections import CollectionService
from rag_service.services.documents import DocumentService
from rag_service.worker import build_worker

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from rag_service.jobs.worker import Worker
    from rag_service.retrieval.embedders import Embedder

DATASET = "scifact"
DATASET_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATASET_LICENSE = "CC BY-NC 2.0"
EVALS_DIR = Path(__file__).resolve().parent
MODES: tuple[SearchMode, ...] = get_args(SearchMode)
# Chunks retrieved per query before mapping to documents; the API's maximum `k`.
DEFAULT_DEPTH = 50
INGEST_TIMEOUT_SECONDS = 3600
# Queries run untimed in every mode before measuring, so no mode pays for cold caches.
WARM_UP_QUERIES = 20


@dataclass(frozen=True, slots=True)
class Dataset:
    corpus: dict[str, tuple[str, str]]  # doc ID -> (title, text)
    queries: dict[str, str]  # query ID -> text, only queries with judgements
    qrels: dict[str, dict[str, int]]  # query ID -> doc ID -> relevance grade


@dataclass(frozen=True, slots=True)
class IngestReport:
    filenames: dict[uuid.UUID, str]  # service document ID -> corpus doc ID
    documents: int
    chunks: int
    failed: int
    duplicates: int
    seconds: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieval evaluation on BEIR SciFact.")
    parser.add_argument("--split", default="test", help="qrels split to evaluate (default: test)")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="chunks per query")
    parser.add_argument("--limit-queries", type=int, help="evaluate only the first N queries")
    parser.add_argument(
        "--max-docs",
        type=int,
        help="ingest at most N documents: every judged document plus distractors (faster, "
        "but scores are not comparable to the full corpus)",
    )
    parser.add_argument("--database-url", help="defaults to DATABASE_URL")
    parser.add_argument("--cache-dir", type=Path, default=EVALS_DIR / ".cache")
    parser.add_argument("--results-dir", type=Path, default=EVALS_DIR / "results")
    parser.add_argument("--keep", action="store_true", help="keep the eval collection afterwards")
    return parser.parse_args()


def download(cache_dir: Path) -> Path:
    target = cache_dir / DATASET
    if (target / "corpus.jsonl").exists():
        return target
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / f"{DATASET}.zip"
    if not archive.exists():
        print(f"Downloading {DATASET_URL}")
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(DATASET_URL, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.replace(archive)
    root = cache_dir.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.namelist():
            if not (root / member).resolve().is_relative_to(root):
                raise RuntimeError(f"Refusing to extract {member!r} outside {root}")
        bundle.extractall(root)
    return target


def load_dataset(path: Path, split: str) -> Dataset:
    corpus: dict[str, tuple[str, str]] = {}
    with (path / "corpus.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            corpus[str(row["_id"])] = (row.get("title") or "", row.get("text") or "")

    all_queries: dict[str, str] = {}
    with (path / "queries.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            all_queries[str(row["_id"])] = row["text"]

    qrels: dict[str, dict[str, int]] = {}
    with (path / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as tsv:
        reader = csv.reader(tsv, delimiter="\t")
        next(reader)  # header: query-id, corpus-id, score
        for query_id, doc_id, grade in reader:
            if int(grade) > 0:
                qrels.setdefault(query_id, {})[doc_id] = int(grade)

    queries = {query_id: all_queries[query_id] for query_id in qrels}
    return Dataset(corpus=corpus, queries=queries, qrels=qrels)


def subset(dataset: Dataset, *, limit_queries: int | None, max_docs: int | None) -> Dataset:
    query_ids = list(dataset.queries)[:limit_queries]
    qrels = {query_id: dataset.qrels[query_id] for query_id in query_ids}
    corpus = dataset.corpus
    if max_docs is not None:
        judged = {doc_id for grades in qrels.values() for doc_id in grades if doc_id in corpus}
        keep = list(judged)
        keep += [doc_id for doc_id in corpus if doc_id not in judged][
            : max(0, max_docs - len(keep))
        ]
        corpus = {doc_id: corpus[doc_id] for doc_id in keep}
    return Dataset(
        corpus=corpus,
        queries={query_id: dataset.queries[query_id] for query_id in query_ids},
        qrels=qrels,
    )


def render(title: str, body: str) -> bytes:
    """One Markdown file per abstract: the title becomes the chunks' heading."""
    return f"# {title}\n\n{body}\n".encode() if title else f"{body}\n".encode()


async def ingest(
    settings: Settings,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    dataset: Dataset,
    collection_id: uuid.UUID,
) -> IngestReport:
    started = time.perf_counter()
    filenames: dict[uuid.UUID, str] = {}
    duplicates = 0
    async with sessionmaker() as session:
        documents = DocumentService(
            session,
            max_upload_bytes=settings.max_upload_bytes,
            job_max_attempts=settings.job_max_attempts,
        )
        for count, (doc_id, (title, body)) in enumerate(dataset.corpus.items(), start=1):
            try:
                document, _ = await documents.upload(
                    collection_id,
                    filename=f"{doc_id}.md",
                    content_type="text/markdown",
                    data=render(title, body),
                )
            except DuplicateDocumentError:
                duplicates += 1
                continue
            filenames[document.id] = doc_id
            if count % 1000 == 0:
                print(f"  uploaded {count}/{len(dataset.corpus)}")

    print(f"Ingesting {len(filenames)} documents")
    worker = build_worker(settings, sessionmaker, embedder, listen=False)
    await process_until_ingested(worker, sessionmaker, collection_id)

    async with sessionmaker() as session:
        failed = await session.scalar(
            select(func.count())
            .select_from(Document)
            .where(
                Document.collection_id == collection_id,
                Document.status == DocumentStatus.FAILED.value,
            )
        )
        chunks = await session.scalar(
            select(func.count()).select_from(Chunk).where(Chunk.collection_id == collection_id)
        )
    return IngestReport(
        filenames=filenames,
        documents=len(filenames),
        chunks=int(chunks or 0),
        failed=int(failed or 0),
        duplicates=duplicates,
        seconds=time.perf_counter() - started,
    )


async def process_until_ingested(
    worker: Worker, sessionmaker: async_sessionmaker[AsyncSession], collection_id: uuid.UUID
) -> None:
    """Run jobs until every document is ready or failed.

    Loops because a job can be waiting out a retry delay, or be held by another worker process.
    """
    unfinished = (DocumentStatus.PENDING.value, DocumentStatus.PROCESSING.value)
    deadline = time.monotonic() + INGEST_TIMEOUT_SECONDS
    while True:
        await worker.run_until_idle()
        async with sessionmaker() as session:
            remaining = await session.scalar(
                select(func.count())
                .select_from(Document)
                .where(Document.collection_id == collection_id, Document.status.in_(unfinished))
            )
        if not remaining:
            return
        if time.monotonic() > deadline:
            raise TimeoutError(f"{remaining} documents still not ingested")
        print(f"  waiting for {remaining} documents (retrying, or held by another worker)")
        await asyncio.sleep(2)


async def settle(
    settings: Settings,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    tuning: VectorSearchTuning,
    dataset: Dataset,
    collection_id: uuid.UUID,
    modes: list[SearchMode],
    depth: int,
) -> None:
    """Prepare for timing: fresh planner statistics, then warm caches in every mode.

    After a bulk load the planner's statistics are stale until autovacuum analyzes the tables,
    which would otherwise happen in the middle of whichever mode is timed first.
    """
    async with sessionmaker() as session:
        await session.execute(text("ANALYZE documents, chunks"))
        await session.commit()
    for query in list(dataset.queries.values())[:WARM_UP_QUERIES]:
        for mode in modes:
            async with sessionmaker() as session:
                service = SearchService(
                    session,
                    embedder,
                    tuning,
                    candidates=settings.retrieval_candidates,
                    rrf_k=settings.rrf_k,
                )
                await service.search(collection_id, query, k=depth, mode=mode)


async def evaluate_mode(
    settings: Settings,
    sessionmaker: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    tuning: VectorSearchTuning,
    dataset: Dataset,
    ingested: IngestReport,
    collection_id: uuid.UUID,
    *,
    mode: SearchMode,
    depth: int,
) -> dict[str, Any]:
    scores: dict[str, list[float]] = {"recall@5": [], "recall@10": [], "mrr@10": [], "ndcg@10": []}
    latencies: list[float] = []
    for query_id, query in dataset.queries.items():
        started = time.perf_counter()
        async with sessionmaker() as session:
            service = SearchService(
                session,
                embedder,
                tuning,
                candidates=settings.retrieval_candidates,
                rrf_k=settings.rrf_k,
            )
            hits = await service.search(collection_id, query, k=depth, mode=mode)
        latencies.append((time.perf_counter() - started) * 1000)

        ranked = dedupe([ingested.filenames[hit.document_id] for hit in hits])
        grades = dataset.qrels[query_id]
        scores["recall@5"].append(recall_at_k(ranked, grades, 5))
        scores["recall@10"].append(recall_at_k(ranked, grades, 10))
        scores["mrr@10"].append(mrr_at_k(ranked, grades, 10))
        scores["ndcg@10"].append(ndcg_at_k(ranked, grades, 10))

    result: dict[str, Any] = {name: round(statistics.fmean(v), 4) for name, v in scores.items()}
    result["latency_ms"] = {
        "p50": round(percentile(latencies, 0.50), 1),
        "p95": round(percentile(latencies, 0.95), 1),
    }
    return result


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


async def environment(sessionmaker: async_sessionmaker[AsyncSession]) -> dict[str, str]:
    async with sessionmaker() as session:
        postgres = await session.scalar(text("SHOW server_version"))
        pgvector = await session.scalar(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        )
    return {
        "postgres": str(postgres),
        "pgvector": str(pgvector),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
    }


def print_table(results: dict[str, dict[str, Any]]) -> None:
    print()
    print("| Mode    | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |")
    print("|---------|----------|-----------|--------|---------|--------|--------|")
    for mode, row in results.items():
        latency = row["latency_ms"]
        print(
            f"| {mode:<7} | {row['recall@5']:.4f}   | {row['recall@10']:.4f}    "
            f"| {row['mrr@10']:.4f} | {row['ndcg@10']:.4f}  "
            f"| {latency['p50']:>6.1f} | {latency['p95']:>6.1f} |"
        )
    print()


async def main(args: argparse.Namespace) -> None:
    settings = Settings(database_url=args.database_url) if args.database_url else Settings()
    configure_logging("WARNING", "console")

    full = load_dataset(download(args.cache_dir), args.split)
    dataset = subset(full, limit_queries=args.limit_queries, max_docs=args.max_docs)
    print(
        f"{DATASET}/{args.split}: {len(dataset.corpus)} documents, {len(dataset.queries)} queries"
    )

    engine = create_engine(settings)
    sessionmaker = create_sessionmaker(engine)
    embedder = build_embedder(settings)
    tuning = VectorSearchTuning(settings.hnsw_ef_search)
    async with sessionmaker() as session:
        collection = await CollectionService(session).create(
            f"eval-{DATASET}-{uuid.uuid4().hex[:8]}", f"BEIR {DATASET} retrieval eval"
        )
    try:
        await embedder.warm_up()
        ingested = await ingest(settings, sessionmaker, embedder, dataset, collection.id)
        print(
            f"Ingested {ingested.documents} documents into {ingested.chunks} chunks "
            f"in {ingested.seconds:.0f}s ({ingested.failed} failed)"
        )
        await settle(
            settings,
            sessionmaker,
            embedder,
            tuning,
            dataset,
            collection.id,
            args.modes,
            args.depth,
        )
        results: dict[str, dict[str, Any]] = {}
        for mode in args.modes:
            print(f"Evaluating {mode}")
            results[mode] = await evaluate_mode(
                settings,
                sessionmaker,
                embedder,
                tuning,
                dataset,
                ingested,
                collection.id,
                mode=mode,
                depth=args.depth,
            )
        report = {
            "dataset": {
                "name": f"BEIR/{DATASET}",
                "split": args.split,
                "url": DATASET_URL,
                "license": DATASET_LICENSE,
                "documents": len(dataset.corpus),
                "queries": len(dataset.queries),
                "subset": len(dataset.corpus) < len(full.corpus)
                or len(dataset.queries) < len(full.queries),
            },
            "config": {
                "embedder": settings.embedder,
                "embedding_model": (
                    settings.embedding_model if settings.embedder == "fastembed" else None
                ),
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
                "retrieval_candidates": settings.retrieval_candidates,
                "rrf_k": settings.rrf_k,
                "hnsw_ef_search": settings.hnsw_ef_search,
                "depth": args.depth,
            },
            "ingest": {
                "documents": ingested.documents,
                "chunks": ingested.chunks,
                "failed": ingested.failed,
                "duplicates_skipped": ingested.duplicates,
                "seconds": round(ingested.seconds, 1),
            },
            "environment": await environment(sessionmaker),
            "results": results,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    finally:
        if args.keep:
            print(f"Kept collection {collection.id} ({collection.name})")
        else:
            async with sessionmaker() as session:
                await CollectionService(session).delete(collection.id)
        await engine.dispose()

    print_table(results)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output = args.results_dir / f"{DATASET}-{settings.embedder}-{stamp}.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {output}")


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
