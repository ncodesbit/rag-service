"""Text embedders.

`FastEmbedEmbedder` runs a local ONNX model (no API calls, no GPU). Inference is CPU-bound, so
it runs in a worker thread and is serialised per process: onnxruntime already parallelises a
single batch across cores, and running several batches at once only adds contention.

`HashingEmbedder` is a deterministic bag-of-words feature hasher. It has no semantic
understanding, but texts sharing words land close together, which makes it a fast, offline,
dependency-free stand-in for tests and demos.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import TYPE_CHECKING, Any, Protocol

from rag_service.core.config import EMBEDDING_DIMENSIONS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rag_service.core.config import Settings


class Embedder(Protocol):
    @property
    def dimensions(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...

    async def warm_up(self) -> None:
        """Load models ahead of the first request (may download weights)."""
        ...


class FastEmbedEmbedder:
    def __init__(
        self, model_name: str, *, batch_size: int = 32, cache_dir: str | None = None
    ) -> None:
        self._model_name = model_name
        self._batch_size = batch_size
        self._cache_dir = cache_dir
        self._model: Any = None
        self._lock = asyncio.Lock()

    @property
    def dimensions(self) -> int:
        return EMBEDDING_DIMENSIONS

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        async with self._lock:
            model = await self._load()
            return await asyncio.to_thread(self._run, model.passage_embed, list(texts))

    async def embed_query(self, text: str) -> list[float]:
        async with self._lock:
            model = await self._load()
            vectors = await asyncio.to_thread(self._run, model.query_embed, [text])
        return vectors[0]

    async def warm_up(self) -> None:
        async with self._lock:
            await self._load()

    async def _load(self) -> Any:
        if self._model is None:
            self._model = await asyncio.to_thread(self._create_model)
        return self._model

    def _create_model(self) -> Any:
        from fastembed import TextEmbedding  # noqa: PLC0415 - heavy import, keep it lazy

        model = TextEmbedding(model_name=self._model_name, cache_dir=self._cache_dir)
        if model.embedding_size != EMBEDDING_DIMENSIONS:
            raise ValueError(
                f"Embedding model {self._model_name} produces {model.embedding_size}-d vectors; "
                f"the schema stores {EMBEDDING_DIMENSIONS}-d vectors"
            )
        return model

    def _run(self, embed: Any, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in embed(texts, batch_size=self._batch_size)]


_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dimensions: int = EMBEDDING_DIMENSIONS) -> None:
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self.embed(text)

    async def warm_up(self) -> None:
        return None

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            # pgvector cannot compute a cosine distance for the zero vector; use a fixed
            # unit vector so empty/symbol-only texts are still storable and searchable.
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    return FastEmbedEmbedder(
        settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        cache_dir=settings.embedding_cache_dir,
    )
