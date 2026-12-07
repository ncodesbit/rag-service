"""Select the configured answer generator."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rag_service.generation.claude import ClaudeAnswerGenerator
from rag_service.generation.extractive import ExtractiveAnswerGenerator

if TYPE_CHECKING:
    from rag_service.core.config import Settings
    from rag_service.generation.base import AnswerGenerator


def build_generator(settings: Settings) -> AnswerGenerator:
    if settings.answer_provider == "extractive":
        return ExtractiveAnswerGenerator()
    # Credentials resolve on the first request (ANTHROPIC_API_KEY, or an `ant auth login`
    # profile); a missing credential surfaces as `llm_unavailable`, not a startup crash.
    return ClaudeAnswerGenerator(
        model=settings.anthropic_model,
        effort=settings.answer_effort,
        max_tokens=settings.answer_max_tokens,
    )
