"""Persistent ChromaDB vector store service."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.services.text_chunker import TextChunk

logger = logging.getLogger(__name__)


class ChromaServiceError(Exception):
    """Raised when ChromaDB operations fail."""


class ChromaService:
    """Manages persistent storage, similarity search, and deletion in ChromaDB."""

    def __init__(self, persist_directory: Path, collection_name: str = "cs_knowledge_base") -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        try:
            self._client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine", "description": "Computer Science study materials"},
            )
            logger.info(
                "ChromaDB initialized at '%s' | collection='%s' | vectors=%d",
                self.persist_directory,
                self.collection_name,
                self._collection.count(),
            )
        except Exception as exc:
            logger.exception("Failed to initialize ChromaDB")
            raise ChromaServiceError(f"ChromaDB initialization failed: {exc}") from exc

    def add_chunks(self, chunks: List[TextChunk], embeddings: List[List[float]]) -> int:
        """Upsert chunks and their precomputed embeddings into ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ChromaServiceError("Chunk count and embedding count must match.")

        # Batch upserts to stay well within SQLite parameter limits for large textbooks
        batch_size = 200
        total = 0
        try:
            for start in range(0, len(chunks), batch_size):
                end = start + batch_size
                batch_chunks = chunks[start:end]
                batch_embeddings = embeddings[start:end]
                self._collection.upsert(
                    ids=[c.chunk_id for c in batch_chunks],
                    documents=[c.text for c in batch_chunks],
                    embeddings=batch_embeddings,
                    metadatas=[c.metadata for c in batch_chunks],
                )
                total += len(batch_chunks)
            logger.info("Stored %d chunk vector(s) in ChromaDB collection '%s'.", total, self.collection_name)
            return total
        except Exception as exc:
            logger.exception("Failed to add chunks to ChromaDB")
            raise ChromaServiceError(f"Failed to store vectors in ChromaDB: {exc}") from exc

    def query(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        subject: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Perform semantic similarity search with optional subject metadata filtering."""
        total_vectors = self.count()
        if total_vectors == 0:
            return []

        n_results = min(max(1, top_k), total_vectors)
        where_filter: Optional[Dict[str, Any]] = None
        if subject and subject.strip() and subject.strip().lower() != "all":
            where_filter = {"subject": subject.strip()}

        try:
            query_kwargs: Dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"],
            }
            if where_filter:
                query_kwargs["where"] = where_filter

            results = self._collection.query(**query_kwargs)
        except Exception as exc:
            logger.exception("ChromaDB query failed")
            raise ChromaServiceError(f"Vector similarity search failed: {exc}") from exc

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: List[Dict[str, Any]] = []
        for chunk_id, doc_text, meta, distance in zip(ids, documents, metadatas, distances):
            # With cosine space, Chroma returns distance = 1 - cosine_similarity in [0, 2]
            similarity = max(0.0, min(1.0, 1.0 - float(distance)))
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "text": doc_text or "",
                    "metadata": meta or {},
                    "distance": float(distance),
                    "similarity_score": round(similarity, 4),
                }
            )
        hits.sort(key=lambda item: item["similarity_score"], reverse=True)
        return hits

    def has_file_hash(self, file_hash: str) -> bool:
        """Check whether a document with the given SHA-256 hash already exists in ChromaDB."""
        try:
            existing = self._collection.get(where={"file_hash": file_hash}, limit=1, include=[])
            return len(existing.get("ids") or []) > 0
        except Exception:
            return False

    def delete_document(self, document_id: str) -> int:
        """Delete all vectors associated with a document_id and return the removed count."""
        try:
            existing = self._collection.get(where={"document_id": document_id}, include=[])
            ids_to_delete = existing.get("ids") or []
            if ids_to_delete:
                self._collection.delete(where={"document_id": document_id})
            logger.info("Deleted %d vector(s) for document_id='%s'.", len(ids_to_delete), document_id)
            return len(ids_to_delete)
        except Exception as exc:
            logger.exception("Failed to delete vectors for document_id='%s'", document_id)
            raise ChromaServiceError(f"Failed to delete document vectors: {exc}") from exc

    def count(self) -> int:
        """Return total number of stored chunk vectors."""
        try:
            return int(self._collection.count())
        except Exception:
            return 0

    def get_status(self) -> Dict[str, Any]:
        """Return health status for ChromaDB."""
        try:
            vector_count = self.count()
            return {
                "status": "ok",
                "persist_directory": str(self.persist_directory),
                "collection": self.collection_name,
                "vector_count": vector_count,
            }
        except Exception as exc:
            return {
                "status": "error",
                "persist_directory": str(self.persist_directory),
                "collection": self.collection_name,
                "error": str(exc),
            }
