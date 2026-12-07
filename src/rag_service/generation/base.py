"""Answer generation interface.

A generator turns a question plus retrieved passages into a stream of typed events. The API
layer forwards the events as SSE, or folds them into a single JSON answer; generators never
know which.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag_service.retrieval.search import RetrievedChunk


@dataclass(frozen=True, slots=True)
class Citation:
    source_index: int
    """0-based index into the sources the answer was generated from."""
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    cited_text: str

    @classmethod
    def for_source(cls, sources: Sequence[RetrievedChunk], index: int, cited_text: str) -> Citation:
        source = sources[index]
        return cls(
            source_index=index,
            chunk_id=source.chunk_id,
            document_id=source.document_id,
            filename=source.filename,
            cited_text=cited_text,
        )


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class BlockStart:
    index: int


@dataclass(frozen=True, slots=True)
class TextDelta:
    index: int
    text: str


@dataclass(frozen=True, slots=True)
class CitationAdded:
    index: int
    citation: Citation


@dataclass(frozen=True, slots=True)
class Done:
    provider: str
    model: str | None
    stop_reason: str | None
    usage: Usage | None


AnswerEvent = BlockStart | TextDelta | CitationAdded | Done


class AnswerGenerator(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def block_separator(self) -> str:
        """How blocks are joined into the plain-text answer."""
        ...

    def stream(
        self, question: str, sources: Sequence[RetrievedChunk]
    ) -> AsyncGenerator[AnswerEvent]:
        """Yield block/delta/citation events and finish with exactly one `Done`.

        Raises `LLMUnavailableError` when the backing model cannot be reached.
        """
        ...

    async def aclose(self) -> None:
        """Release network resources."""
        ...
