"""Offline answer generator: quotes the best passages verbatim, each with its citation.

Useful without an API key, in tests, and as a transparent baseline: what you see is exactly
what retrieval found.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rag_service.generation.base import BlockStart, Citation, CitationAdded, Done, TextDelta

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag_service.generation.base import AnswerEvent
    from rag_service.retrieval.search import RetrievedChunk

MAX_PASSAGES = 3


class ExtractiveAnswerGenerator:
    provider = "extractive"
    block_separator = "\n\n"

    async def stream(
        self, question: str, sources: Sequence[RetrievedChunk]
    ) -> AsyncGenerator[AnswerEvent]:
        for index, source in enumerate(sources[:MAX_PASSAGES]):
            yield BlockStart(index=index)
            yield TextDelta(index=index, text=source.text)
            yield CitationAdded(
                index=index, citation=Citation.for_source(sources, index, source.text)
            )
        yield Done(provider=self.provider, model=None, stop_reason=None, usage=None)

    async def aclose(self) -> None:
        return None
