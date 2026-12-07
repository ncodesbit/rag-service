from __future__ import annotations

from rag_service.generation.base import BlockStart, CitationAdded, Done, TextDelta
from rag_service.generation.extractive import ExtractiveAnswerGenerator
from rag_service.services.answers import NO_RESULTS_MESSAGE, AnswerService
from tests.factories import make_chunk


async def test_extractive_quotes_top_three_sources_with_citations() -> None:
    sources = [make_chunk(f"passage {i}", ordinal=i) for i in range(5)]
    events = [e async for e in ExtractiveAnswerGenerator().stream("q", sources)]

    assert events[0] == BlockStart(index=0)
    assert events[1] == TextDelta(index=0, text="passage 0")
    citation = events[2]
    assert isinstance(citation, CitationAdded)
    assert citation.citation.source_index == 0
    assert citation.citation.chunk_id == sources[0].chunk_id
    assert citation.citation.cited_text == "passage 0"
    assert len(events) == 3 * 3 + 1
    assert events[-1] == Done(provider="extractive", model=None, stop_reason=None, usage=None)


async def test_answer_collects_blocks_and_joins_text() -> None:
    sources = [make_chunk("first"), make_chunk("second")]
    answer = await AnswerService(ExtractiveAnswerGenerator()).answer("q", sources)

    assert answer.answer == "first\n\nsecond"
    assert [b.text for b in answer.blocks] == ["first", "second"]
    assert [[c.source_index for c in b.citations] for b in answer.blocks] == [[0], [1]]
    assert (answer.provider, answer.model, answer.stop_reason) == ("extractive", None, None)


async def test_no_sources_short_circuits_without_calling_the_generator() -> None:
    class ExplodingGenerator(ExtractiveAnswerGenerator):
        provider = "anthropic"

        def stream(self, question, sources):  # type: ignore[no-untyped-def]
            raise AssertionError("the LLM must not be called without sources")

    service = AnswerService(ExplodingGenerator())
    events = [e async for e in service.stream("q", [])]
    assert events == [
        BlockStart(index=0),
        TextDelta(index=0, text=NO_RESULTS_MESSAGE),
        Done(provider="anthropic", model=None, stop_reason=None, usage=None),
    ]
    answer = await service.answer("q", [])
    assert answer.answer == NO_RESULTS_MESSAGE
    assert answer.blocks[0].citations == []
    assert answer.provider == "anthropic"
