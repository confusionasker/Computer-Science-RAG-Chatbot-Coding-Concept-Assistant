"""Embedding service powered by configurable, local-first Sentence Transformers models."""

from __future__ import annotations

import logging
import os
import threading
from typing import List

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Raised when the embedding model fails to load or encode text."""


class EmbeddingService:
    """Lazy-loading wrapper around SentenceTransformers with local-cache priority."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._model = None
        self._lock = threading.Lock()
        self._load_error: str | None = None
        self._loaded_locally: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_model(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer

                if self.local_files_only:
                    os.environ.setdefault("HF_HUB_OFFLINE", "1")
                    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
                    logger.info(
                        "Loading embedding model '%s' locally (offline cache) on '%s'...",
                        self.model_name,
                        self.device,
                    )
                    try:
                        self._model = SentenceTransformer(
                            self.model_name,
                            device=self.device,
                            local_files_only=True,
                        )
                        self._loaded_locally = True
                    except Exception as local_exc:
                        logger.warning(
                            "Local cache miss for '%s' (%s). Falling back to download...",
                            self.model_name,
                            local_exc,
                        )
                        os.environ.pop("HF_HUB_OFFLINE", None)
                        os.environ.pop("TRANSFORMERS_OFFLINE", None)
                        self._model = SentenceTransformer(self.model_name, device=self.device)
                        self._loaded_locally = False
                else:
                    logger.info(
                        "Loading embedding model '%s' on device '%s'...",
                        self.model_name,
                        self.device,
                    )
                    self._model = SentenceTransformer(self.model_name, device=self.device)
                    self._loaded_locally = False

                self._load_error = None
                logger.info(
                    "Embedding model '%s' loaded successfully (local_only=%s).",
                    self.model_name,
                    self._loaded_locally,
                )
                return self._model
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Failed to load embedding model '%s'", self.model_name)
                raise EmbeddingServiceError(
                    f"Failed to load embedding model '{self.model_name}': {exc}"
                ) from exc

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """Generate normalized embedding vectors for a batch of document chunks."""
        if not texts:
            return []
        model = self._ensure_model()
        try:
            vectors = model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return vectors.tolist()
        except Exception as exc:
            logger.exception("Embedding generation failed for %d texts", len(texts))
            raise EmbeddingServiceError(f"Failed to generate embeddings: {exc}") from exc

    def embed_query(self, query: str) -> List[float]:
        """Generate a normalized embedding vector for a user query."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise EmbeddingServiceError("Cannot embed an empty query.")
        return self.embed_texts([cleaned], batch_size=1)[0]

    def get_status(self) -> dict:
        """Return diagnostic information about the embedding model."""
        dim = None
        if self._model is not None:
            try:
                if hasattr(self._model, "get_embedding_dimension"):
                    dim = int(self._model.get_embedding_dimension())
                else:
                    dim = int(self._model.get_sentence_embedding_dimension())
            except Exception:
                dim = None
        return {
            "model": self.model_name,
            "device": self.device,
            "local_files_only": self.local_files_only,
            "loaded_from_local_cache": self._loaded_locally,
            "loaded": self.is_loaded,
            "dimension": dim,
            "error": self._load_error,
        }
