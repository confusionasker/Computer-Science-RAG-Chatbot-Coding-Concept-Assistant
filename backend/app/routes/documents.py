"""Document management endpoints (list, filter by subject, delete with vector cleanup)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.config import CS_SUBJECTS
from app.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import DeleteResponse, DocumentListResponse
from app.services.chroma_service import ChromaServiceError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Documents"])


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    subject: Optional[str] = Query(default=None, description="Optional CS subject filter"),
    services: ServiceContainer = Depends(get_services),
) -> DocumentListResponse:
    """List all uploaded study documents and their metadata."""
    docs = services.storage.list_documents(subject=subject)
    total_chunks = sum(d.chunk_count for d in docs)
    return DocumentListResponse(documents=docs, total=len(docs), total_chunks=total_chunks)


@router.get("/subjects")
async def list_subjects(services: ServiceContainer = Depends(get_services)) -> dict:
    """Return supported Computer Science subjects along with uploaded document counts."""
    docs = services.storage.list_documents()
    counts: dict[str, int] = {s: 0 for s in CS_SUBJECTS}
    for doc in docs:
        counts[doc.subject] = counts.get(doc.subject, 0) + 1
    return {
        "subjects": [
            {"name": name, "document_count": count}
            for name, count in counts.items()
        ],
        "total_documents": len(docs),
    }


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    services: ServiceContainer = Depends(get_services),
) -> DeleteResponse:
    """Delete an uploaded document from SQLite, disk storage, and ChromaDB vectors."""
    existing = services.storage.get_document(document_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' was not found.",
        )

    record, stored_path_str = existing

    try:
        deleted_vectors = services.chroma.delete_document(document_id)
    except ChromaServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    services.storage.delete_document(document_id)

    stored_path = Path(stored_path_str)
    if stored_path.exists():
        try:
            stored_path.unlink()
        except OSError as exc:
            logger.warning("Could not delete file '%s' from disk: %s", stored_path, exc)

    logger.info("Deleted document '%s' (%s) and %d vectors", record.filename, document_id, deleted_vectors)
    return DeleteResponse(
        success=True,
        message=f"Deleted '{record.filename}' and removed {deleted_vectors} vector(s) from ChromaDB.",
        deleted_id=document_id,
        deleted_vectors=deleted_vectors,
    )
