"""Application configuration and constants for the CS RAG Chatbot backend."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]

CS_SUBJECTS: List[str] = [
    "Data Structures and Algorithms",
    "Python Programming",
    "C and C++ Programming",
    "Java Programming",
    "Object-Oriented Programming",
    "Database Management Systems",
    "Operating Systems",
    "Computer Networks",
    "Software Engineering",
    "Artificial Intelligence and Machine Learning",
    "General Computer Science",
]


class Settings(BaseSettings):
    """Typed environment-driven settings."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server
    app_name: str = "Computer Science RAG Chatbot"
    app_env: str = "development"
    host: str = "127.0.0.1"
    port: int = 8000
    debug: bool = True
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Storage & Uploads
    max_file_size_mb: int = 20
    allowed_extensions: str = ".pdf,.txt,.docx"
    upload_dir: str = "./data/uploads"
    database_path: str = "./data/cs_rag.db"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "cs_knowledge_base"

    # Embeddings (local-first Sentence Transformers)
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    embedding_local_only: bool = True

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval & Chat Mode
    top_k: int = 5
    similarity_threshold: float = 0.28
    max_context_chars: int = 6000
    max_history_turns: int = 6
    default_chat_mode: str = "cs_expert"  # "rag_only" | "cs_expert"

    # LLM
    llm_provider: str = "ollama"  # "ollama" | "mistral_local" | "openai_compatible"
    llm_temperature: float = 0.2
    llm_max_tokens: int = 1500
    llm_timeout_seconds: float = 120.0

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"

    # Mistral Local (Ollama-compatible or OpenAI-compatible remote/local server)
    mistral_local_url: str = "http://127.0.0.1:3041"
    mistral_local_model: str = "mistral-small:24b"

    # OpenAI-compatible provider (optional)
    openai_api_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    # Logging
    log_level: str = "INFO"

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if not path.is_absolute():
            path = (BACKEND_ROOT / path).resolve()
        return path

    @property
    def upload_path(self) -> Path:
        return self.resolve_path(self.upload_dir)

    @property
    def db_path(self) -> Path:
        return self.resolve_path(self.database_path)

    @property
    def chroma_path(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    @property
    def allowed_ext_set(self) -> set[str]:
        return {
            ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
            for ext in self.allowed_extensions.split(",")
            if ext.strip()
        }

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings and ensure runtime directories exist."""
    settings = Settings()
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    return settings


def configure_logging(level: str = "INFO") -> None:
    """Configure structured application logging."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
