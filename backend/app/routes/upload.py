"""Document upload and ingestion endpoints."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import DocumentRecord, UploadResponse, UploadResultItem
from app.services.chroma_service import ChromaServiceError
from app.services.document_loader import DocumentExtractionError, DocumentLoader
from app.services.embedding_service import EmbeddingServiceError
from app.utils.helpers import (
    compute_sha256_bytes,
    normalize_subject,
    sanitize_filename,
    utc_now_iso,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Upload"])


def ingest_file_bytes(
    services: ServiceContainer,
    raw_bytes: bytes,
    original_filename: str,
    subject: str,
) -> UploadResultItem:
    """Shared ingestion pipeline: validate -> deduplicate -> save -> extract -> chunk -> embed -> store."""
    cfg = services.settings
    safe_name = sanitize_filename(original_filename)
    suffix = Path(safe_name).suffix.lower()

    if suffix not in cfg.allowed_ext_set:
        return UploadResultItem(
            filename=safe_name,
            status="error",
            message=f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {', '.join(sorted(cfg.allowed_ext_set))}.",
        )

    if not raw_bytes:
        return UploadResultItem(
            filename=safe_name,
            status="error",
            message="The uploaded file is empty.",
        )

    if len(raw_bytes) > cfg.max_file_size_bytes:
        return UploadResultItem(
            filename=safe_name,
            status="error",
            message=f"File exceeds the maximum allowed size of {cfg.max_file_size_mb} MB.",
        )

    file_hash = compute_sha256_bytes(raw_bytes)

    # Duplicate protection against both SQLite registry and ChromaDB metadata
    existing_doc = services.storage.get_document_by_hash(file_hash)
    if existing_doc is not None:
        return UploadResultItem(
            filename=safe_name,
            status="duplicate",
            message=f"Skipped duplicate content: already ingested as '{existing_doc.filename}' ({existing_doc.subject}).",
            document=existing_doc,
        )

    if services.chroma.has_file_hash(file_hash):
        return UploadResultItem(
            filename=safe_name,
            status="duplicate",
            message="Skipped duplicate content: identical file hash already exists in ChromaDB.",
        )

    document_id = str(uuid.uuid4())
    normalized_subject = normalize_subject(subject)
    stored_filename = f"{document_id}_{safe_name}"
    stored_path = cfg.upload_path / stored_filename

    try:
        cfg.upload_path.mkdir(parents=True, exist_ok=True)
        stored_path.write_bytes(raw_bytes)

        loaded = DocumentLoader.load(stored_path, display_filename=safe_name)
        uploaded_at = utc_now_iso()

        chunks = services.chunker.chunk_document(
            document=loaded,
            document_id=document_id,
            subject=normalized_subject,
            file_hash=file_hash,
            uploaded_at=uploaded_at,
        )
        if not chunks:
            raise DocumentExtractionError("No meaningful text chunks could be created from the document.")

        chunk_texts = [c.text for c in chunks]
        embeddings = services.embeddings.embed_texts(chunk_texts)
        stored_vectors = services.chroma.add_chunks(chunks, embeddings)

        record = DocumentRecord(
            document_id=document_id,
            filename=safe_name,
            subject=normalized_subject,
            file_type=loaded.file_type,
            file_size_bytes=len(raw_bytes),
            file_hash=file_hash,
            page_count=loaded.page_count,
            chunk_count=stored_vectors,
            uploaded_at=uploaded_at,
        )
        services.storage.add_document(record, stored_path=str(stored_path))

        logger.info(
            "Ingested '%s' | subject='%s' | pages=%d | chunks=%d",
            safe_name,
            normalized_subject,
            loaded.page_count,
            stored_vectors,
        )
        return UploadResultItem(
            filename=safe_name,
            status="uploaded",
            message=f"Successfully processed {loaded.page_count} page(s) into {stored_vectors} chunk(s).",
            document=record,
        )
    except (DocumentExtractionError, EmbeddingServiceError, ChromaServiceError) as exc:
        logger.warning("Ingestion failed for '%s': %s", safe_name, exc)
        _cleanup_failed_ingestion(services, document_id, stored_path)
        return UploadResultItem(filename=safe_name, status="error", message=str(exc))
    except Exception as exc:
        logger.exception("Unexpected error ingesting '%s'", safe_name)
        _cleanup_failed_ingestion(services, document_id, stored_path)
        return UploadResultItem(filename=safe_name, status="error", message=f"Unexpected ingestion error: {exc}")


def _cleanup_failed_ingestion(services: ServiceContainer, document_id: str, stored_path: Path) -> None:
    """Remove partial file/vector artifacts after a failed upload."""
    try:
        if stored_path.exists():
            stored_path.unlink()
    except OSError:
        pass
    try:
        services.chroma.delete_document(document_id)
    except Exception:
        pass


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_200_OK)
async def upload_documents(
    files: Optional[List[UploadFile]] = File(default=None),
    file: Optional[UploadFile] = File(default=None),
    subject: str = Form(default="General Computer Science"),
    services: ServiceContainer = Depends(get_services),
) -> UploadResponse:
    """Upload and ingest one or more PDF, TXT, or DOCX study documents into ChromaDB.

    Accepts either `files` (multiple) or `file` (single) multipart form field for Postman compatibility.
    """
    incoming: List[UploadFile] = []
    if files:
        incoming.extend(files)
    if file:
        incoming.append(file)

    if not incoming:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No file uploaded. Provide a PDF, TXT, or DOCX file under form field 'files' or 'file'.",
        )

    results: List[UploadResultItem] = []
    uploaded_count = 0
    duplicate_count = 0
    error_count = 0

    for upload in incoming:
        try:
            raw_bytes = await upload.read()
        except Exception as exc:
            results.append(
                UploadResultItem(
                    filename=sanitize_filename(upload.filename or "document"),
                    status="error",
                    message=f"Could not read uploaded file: {exc}",
                )
            )
            error_count += 1
            continue
        finally:
            await upload.close()

        item = ingest_file_bytes(
            services=services,
            raw_bytes=raw_bytes,
            original_filename=upload.filename or "document",
            subject=subject,
        )
        results.append(item)
        if item.status == "uploaded":
            uploaded_count += 1
        elif item.status == "duplicate":
            duplicate_count += 1
        else:
            error_count += 1

    if uploaded_count == 0 and duplicate_count == 0 and error_count > 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=results[0].message if len(results) == 1 else "All uploaded files failed to process.",
        )

    return UploadResponse(
        results=results,
        uploaded_count=uploaded_count,
        duplicate_count=duplicate_count,
        error_count=error_count,
    )
