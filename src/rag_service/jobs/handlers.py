"""Job kinds and their handlers."""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any

from rag_service.ingestion.extract import ExtractionError

if TYPE_CHECKING:
    from rag_service.ingestion.pipeline import IngestionPipeline
    from rag_service.jobs.queue import ClaimedJob

INGEST_DOCUMENT = "ingest_document"

Handler = Callable[["ClaimedJob"], Coroutine[Any, Any, None]]


class PermanentJobError(Exception):
    """The job cannot succeed by retrying (bad input). It is failed immediately."""


def build_handlers(pipeline: IngestionPipeline) -> dict[str, Handler]:
    async def ingest_document(job: ClaimedJob) -> None:
        if job.document_id is None:
            raise PermanentJobError("ingest_document job has no document_id")
        try:
            await pipeline.ingest(job.document_id)
        except ExtractionError as exc:
            raise PermanentJobError(str(exc)) from exc

    return {INGEST_DOCUMENT: ingest_document}
