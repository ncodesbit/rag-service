"""Documents (upload, list, fetch, delete) and ingestion jobs."""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Response, UploadFile, status

from rag_service.api.deps import DocumentServiceDep, SettingsDep
from rag_service.schemas.api import DocumentList, DocumentOut, JobOut, UploadAccepted

router = APIRouter(tags=["documents"])


@router.post(
    "/collections/{collection_id}/documents",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=UploadAccepted,
)
async def upload_document(
    collection_id: uuid.UUID,
    file: Annotated[
        UploadFile, File(description="A .txt, .md, .markdown, .pdf, .html or .htm file")
    ],
    service: DocumentServiceDep,
    settings: SettingsDep,
) -> UploadAccepted:
    # Read one byte past the limit: enough to detect an oversized file without buffering it.
    data = await file.read(settings.max_upload_bytes + 1)
    document, job = await service.upload(
        collection_id, filename=file.filename, content_type=file.content_type, data=data
    )
    return UploadAccepted(
        document=DocumentOut.model_validate(document), job=JobOut.model_validate(job)
    )


@router.get("/collections/{collection_id}/documents", response_model=DocumentList)
async def list_documents(collection_id: uuid.UUID, service: DocumentServiceDep) -> DocumentList:
    documents = await service.list(collection_id)
    return DocumentList(items=[DocumentOut.model_validate(d) for d in documents])


@router.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document(document_id: uuid.UUID, service: DocumentServiceDep) -> DocumentOut:
    return DocumentOut.model_validate(await service.get(document_id))


@router.delete(
    "/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response
)
async def delete_document(document_id: uuid.UUID, service: DocumentServiceDep) -> Response:
    await service.delete(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/jobs/{job_id}", response_model=JobOut, tags=["jobs"])
async def get_job(job_id: uuid.UUID, service: DocumentServiceDep) -> JobOut:
    return JobOut.model_validate(await service.get_job(job_id))
