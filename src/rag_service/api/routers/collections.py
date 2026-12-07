"""Collections: create, list, fetch, delete."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Response, status

from rag_service.api.deps import CollectionServiceDep
from rag_service.schemas.api import CollectionCreate, CollectionList, CollectionOut

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", status_code=status.HTTP_201_CREATED, response_model=CollectionOut)
async def create_collection(body: CollectionCreate, service: CollectionServiceDep) -> CollectionOut:
    summary = await service.create(body.name, body.description)
    return CollectionOut.model_validate(summary)


@router.get("", response_model=CollectionList)
async def list_collections(service: CollectionServiceDep) -> CollectionList:
    summaries = await service.list()
    return CollectionList(items=[CollectionOut.model_validate(s) for s in summaries])


@router.get("/{collection_id}", response_model=CollectionOut)
async def get_collection(collection_id: uuid.UUID, service: CollectionServiceDep) -> CollectionOut:
    return CollectionOut.model_validate(await service.get(collection_id))


@router.delete("/{collection_id}", status_code=status.HTTP_204_NO_CONTENT, response_class=Response)
async def delete_collection(collection_id: uuid.UUID, service: CollectionServiceDep) -> Response:
    await service.delete(collection_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
