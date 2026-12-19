"""Shared service container initialized once at application startup."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.services.chroma_service import ChromaService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.retrieval_service import RetrievalService
from app.services.storage_service import StorageService
from app.services.text_chunker import TextChunker


@dataclass
class ServiceContainer:
    settings: Settings
    storage: StorageService
    chunker: TextChunker
    embeddings: EmbeddingService
    chroma: ChromaService
    retrieval: RetrievalService
    llm: LLMService


_container: ServiceContainer | None = None


def init_services(settings: Settings | None = None) -> ServiceContainer:
    """Instantiate and cache all backend services."""
    global _container
    cfg = settings or get_settings()
    cfg.upload_path.mkdir(parents=True, exist_ok=True)
    cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.chroma_path.mkdir(parents=True, exist_ok=True)
    storage = StorageService(db_path=cfg.db_path)
    chunker = TextChunker(chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    embeddings = EmbeddingService(
        model_name=cfg.embedding_model,
        device=cfg.embedding_device,
        local_files_only=cfg.embedding_local_only,
    )
    chroma = ChromaService(
        persist_directory=cfg.chroma_path,
        collection_name=cfg.chroma_collection_name,
    )
    retrieval = RetrievalService(
        embedding_service=embeddings,
        chroma_service=chroma,
        default_top_k=cfg.top_k,
        default_threshold=cfg.similarity_threshold,
        max_context_chars=cfg.max_context_chars,
    )
    llm = LLMService(settings=cfg)
    _container = ServiceContainer(
        settings=cfg,
        storage=storage,
        chunker=chunker,
        embeddings=embeddings,
        chroma=chroma,
        retrieval=retrieval,
        llm=llm,
    )
    return _container


def get_services() -> ServiceContainer:
    """FastAPI dependency returning the initialized ServiceContainer."""
    if _container is None:
        return init_services()
    return _container
