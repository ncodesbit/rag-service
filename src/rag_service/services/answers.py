"""Question answering: retrieve, then generate (streamed, or collected into one answer)."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rag_service.generation.base import BlockStart, CitationAdded, Done, TextDelta

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from rag_service.generation.base import AnswerEvent, AnswerGenerator, Citation
    from rag_service.retrieval.search import RetrievedChunk

NO_RESULTS_MESSAGE = "I couldn't find anything relevant to that in this collection."


@dataclass(slots=True)
class CollectedBlock:
    text: str = ""
    citations: list[Citation] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CollectedAnswer:
    answer: str
    blocks: list[CollectedBlock]
    provider: str
    model: str | None
    stop_reason: str | None


class AnswerService:
    def __init__(self, generator: AnswerGenerator) -> None:
        self._generator = generator

    @property
    def provider(self) -> str:
        return self._generator.provider

    async def stream(
        self, question: str, sources: Sequence[RetrievedChunk]
    ) -> AsyncGenerator[AnswerEvent]:
        if not sources:
            # Nothing to ground an answer in: say so without spending an LLM call.
            yield BlockStart(index=0)
            yield TextDelta(index=0, text=NO_RESULTS_MESSAGE)
            yield Done(provider=self.provider, model=None, stop_reason=None, usage=None)
            return
        async with contextlib.aclosing(self._generator.stream(question, sources)) as events:
            async for event in events:
                yield event

    async def answer(self, question: str, sources: Sequence[RetrievedChunk]) -> CollectedAnswer:
        blocks: list[CollectedBlock] = []
        done: Done | None = None
        async for event in self.stream(question, sources):
            match event:
                case BlockStart(index=index):
                    _block(blocks, index)
                case TextDelta(index=index, text=text):
                    _block(blocks, index).text += text
                case CitationAdded(index=index, citation=citation):
                    _block(blocks, index).citations.append(citation)
                case Done():
                    done = event
        if done is None:  # generators must finish with Done; guard against a broken one
            raise RuntimeError("answer stream ended without a Done event")
        separator = "" if not sources else self._generator.block_separator
        return CollectedAnswer(
            answer=separator.join(block.text for block in blocks),
            blocks=blocks,
            provider=done.provider,
            model=done.model,
            stop_reason=done.stop_reason,
        )


def _block(blocks: list[CollectedBlock], index: int) -> CollectedBlock:
    while len(blocks) <= index:
        blocks.append(CollectedBlock())
    return blocks[index]
