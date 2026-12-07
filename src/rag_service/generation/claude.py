"""Answer generation with Claude, using search-result content blocks for native citations.

Each retrieved chunk is sent as a `search_result` block with citations enabled. Claude's
answer then streams back as text blocks; cited spans arrive as `citations_delta` events whose
`search_result_index` points at the block we sent, which is exactly our source index. No
prompt-engineered citation markers, and nothing to parse out of the text afterwards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anthropic
import structlog
from anthropic.types.beta import (
    BetaCitationsDelta,
    BetaCitationSearchResultLocation,
    BetaFallbackBlock,
    BetaRawContentBlockDeltaEvent,
    BetaRawContentBlockStartEvent,
    BetaRawMessageDeltaEvent,
    BetaRawMessageStartEvent,
    BetaTextBlock,
    BetaTextDelta,
)

from rag_service.core.errors import LLMUnavailableError
from rag_service.generation.base import (
    AnswerEvent,
    BlockStart,
    Citation,
    CitationAdded,
    Done,
    TextDelta,
    Usage,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from anthropic.types.beta import (
        BetaContentBlockParam,
        BetaMessageDeltaUsage,
        BetaSearchResultBlockParam,
        BetaUsage,
    )

    from rag_service.core.config import Effort
    from rag_service.retrieval.search import RetrievedChunk

logger = structlog.get_logger(__name__)

SERVER_SIDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"

SYSTEM_PROMPT = (
    "You answer questions using only the search results provided in the user's message. "
    "Ground every factual statement in those results and cite them. If the results do not "
    "contain the answer, say so plainly instead of guessing, and mention what the results do "
    "cover if that is useful. Be concise: short paragraphs, or a list when the answer has "
    "several parts. Write plain text rather than Markdown: the answer is displayed as-is, so "
    "asterisks, pound signs and table pipes would show up literally. Start list items with a "
    "hyphen on a new line."
)

CREDENTIALS_HINT = (
    "Claude API credentials are missing or invalid. Run `ant auth login` or set "
    "ANTHROPIC_API_KEY, or set ANSWER_PROVIDER=extractive to answer without an LLM."
)


def search_result_block(source: RetrievedChunk) -> BetaSearchResultBlockParam:
    return {
        "type": "search_result",
        "source": f"{source.filename}#{source.ordinal}",
        "title": source.filename,
        "content": [{"type": "text", "text": source.text}],
        "citations": {"enabled": True},
    }


def build_user_content(
    question: str, sources: Sequence[RetrievedChunk]
) -> list[BetaContentBlockParam]:
    blocks: list[BetaContentBlockParam] = [search_result_block(source) for source in sources]
    blocks.append({"type": "text", "text": question})
    return blocks


class ClaudeAnswerGenerator:
    provider = "anthropic"
    block_separator = ""  # Claude splits one continuous answer into blocks at citation edges

    def __init__(
        self,
        client: anthropic.AsyncAnthropic | None = None,
        *,
        model: str,
        effort: Effort,
        max_tokens: int,
    ) -> None:
        # The client is created on first use: constructing it resolves credentials, which
        # can fail, and that failure should surface as `llm_unavailable`, not a crash.
        self._client = client
        self._model = model
        self._effort: Effort = effort
        self._max_tokens = max_tokens

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.close()

    def _get_client(self) -> anthropic.AsyncAnthropic:
        if self._client is None:
            self._client = anthropic.AsyncAnthropic()
        return self._client

    async def stream(
        self, question: str, sources: Sequence[RetrievedChunk]
    ) -> AsyncGenerator[AnswerEvent]:
        translator = StreamTranslator(sources, model=self._model)
        try:
            # Thinking is always on for this model family (no `thinking` param to send), and
            # sampling parameters are not accepted, so neither is set here.
            async with self._get_client().beta.messages.stream(
                model=self._model,
                max_tokens=self._max_tokens,
                betas=[SERVER_SIDE_FALLBACK_BETA],
                fallbacks="default",
                output_config={"effort": self._effort},
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_user_content(question, sources)}],
            ) as stream:
                async for event in stream:
                    for answer_event in translator.feed(event):
                        yield answer_event
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            _log_failure(exc)
            raise LLMUnavailableError(CREDENTIALS_HINT) from exc
        except anthropic.RateLimitError as exc:
            _log_failure(exc)
            raise LLMUnavailableError("Claude API rate limit reached; retry shortly") from exc
        except anthropic.APIStatusError as exc:
            _log_failure(exc)
            raise LLMUnavailableError(
                f"Claude API request failed (HTTP {exc.status_code})"
            ) from exc
        except anthropic.APIConnectionError as exc:
            _log_failure(exc)
            raise LLMUnavailableError("Could not reach the Claude API") from exc
        except anthropic.CredentialsError as exc:
            _log_failure(exc)
            raise LLMUnavailableError(CREDENTIALS_HINT) from exc
        except TypeError as exc:
            # Raised by the SDK before sending when no credential source resolved at all.
            if "authentication method" not in str(exc):
                raise
            _log_failure(exc)
            raise LLMUnavailableError(CREDENTIALS_HINT) from exc
        yield translator.finish()


def _log_failure(exc: Exception) -> None:
    # Only metadata: SDK error messages can echo request details we do not want in logs.
    logger.warning(
        "llm.request_failed",
        error_type=type(exc).__name__,
        status_code=getattr(exc, "status_code", None),
        request_id=getattr(exc, "request_id", None),
    )


class StreamTranslator:
    """Maps Anthropic streaming events onto answer events.

    Only text blocks become answer blocks; thinking and fallback blocks are skipped, so the
    SDK's content-block indices are remapped to dense, 0-based answer block indices.
    """

    def __init__(self, sources: Sequence[RetrievedChunk], *, model: str) -> None:
        self._sources = sources
        self._model = model
        self._blocks: dict[int, int] = {}
        self._stop_reason: str | None = None
        self._input_tokens: int | None = None
        self._output_tokens: int | None = None

    def feed(self, event: object) -> list[AnswerEvent]:
        if isinstance(event, BetaRawMessageStartEvent):
            self._model = event.message.model
            self._record_usage(event.message.usage)
        elif isinstance(event, BetaRawContentBlockStartEvent):
            return self._start_block(event)
        elif isinstance(event, BetaRawContentBlockDeltaEvent):
            return self._delta(event)
        elif isinstance(event, BetaRawMessageDeltaEvent):
            if event.delta.stop_reason is not None:
                self._stop_reason = event.delta.stop_reason
            self._record_usage(event.usage)
        # message_stop, content_block_stop and the SDK's convenience events carry nothing new.
        return []

    def finish(self) -> Done:
        usage = None
        if self._output_tokens is not None:
            usage = Usage(input_tokens=self._input_tokens or 0, output_tokens=self._output_tokens)
        return Done(
            provider=ClaudeAnswerGenerator.provider,
            model=self._model,
            stop_reason=self._stop_reason,
            usage=usage,
        )

    def _start_block(self, event: BetaRawContentBlockStartEvent) -> list[AnswerEvent]:
        block = event.content_block
        if isinstance(block, BetaFallbackBlock):
            self._model = block.to.model  # a fallback model continues the answer
            return []
        if not isinstance(block, BetaTextBlock):
            return []
        index = len(self._blocks)
        self._blocks[event.index] = index
        events: list[AnswerEvent] = [BlockStart(index=index)]
        if block.text:
            events.append(TextDelta(index=index, text=block.text))
        for citation in block.citations or []:
            events.extend(self._citation(index, citation))
        return events

    def _delta(self, event: BetaRawContentBlockDeltaEvent) -> list[AnswerEvent]:
        index = self._blocks.get(event.index)
        if index is None:
            return []  # delta for a thinking (or other non-text) block
        delta = event.delta
        if isinstance(delta, BetaTextDelta):
            return [TextDelta(index=index, text=delta.text)] if delta.text else []
        if isinstance(delta, BetaCitationsDelta):
            return self._citation(index, delta.citation)
        return []

    def _citation(self, index: int, citation: object) -> list[AnswerEvent]:
        if not isinstance(citation, BetaCitationSearchResultLocation):
            return []
        source_index = citation.search_result_index
        if not 0 <= source_index < len(self._sources):
            logger.warning("llm.citation_out_of_range", search_result_index=source_index)
            return []
        return [
            CitationAdded(
                index=index,
                citation=Citation.for_source(self._sources, source_index, citation.cited_text),
            )
        ]

    def _record_usage(self, usage: BetaUsage | BetaMessageDeltaUsage) -> None:
        if usage.input_tokens is not None:
            self._input_tokens = (
                usage.input_tokens
                + (usage.cache_creation_input_tokens or 0)
                + (usage.cache_read_input_tokens or 0)
            )
        self._output_tokens = usage.output_tokens
