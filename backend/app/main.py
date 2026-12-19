"""FastAPI entrypoint for the Computer Science RAG Chatbot backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import CS_SUBJECTS, configure_logging, get_settings
from app.dependencies import ServiceContainer, get_services, init_services
from app.routes import chat, documents, upload
from app.schemas.chat_schema import HealthResponse

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services cleanly on startup."""
    logger.info("Starting %s (env=%s)", settings.app_name, settings.app_env)
    if get_services not in app.dependency_overrides:
        services = init_services(settings)
        logger.info(
            "Ready | documents=%d | vectors=%d | llm=%s (%s)",
            services.storage.count_documents(),
            services.chroma.count(),
            services.llm.provider,
            services.llm.active_model,
        )
    yield
    logger.info("Shutting down %s", settings.app_name)


app = FastAPI(
    title=settings.app_name,
    description=(
        "Domain-specific Computer Science RAG Chatbot and Coding Assistant "
        "powered by FastAPI, ChromaDB, Sentence Transformers, and Ollama."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please check server logs."},
    )


app.include_router(upload.router)
app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    provider: str | None = None,
    services: ServiceContainer = Depends(get_services),
) -> HealthResponse:
    """Return backend, ChromaDB, embedding model, and LLM provider health."""
    chroma_status = services.chroma.get_status()
    embedding_status = services.embeddings.get_status()
    llm_status = await services.llm.check_health(provider_override=provider)

    overall_ok = chroma_status.get("status") == "ok" and llm_status.get("status") in ("ok", "configured")
    return HealthResponse(
        status="ok" if overall_ok else "degraded",
        app_name=services.settings.app_name,
        chromadb=chroma_status,
        embedding_model=embedding_status,
        llm=llm_status,
        documents_count=services.storage.count_documents(),
        subjects_available=CS_SUBJECTS,
    )


@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "name": settings.app_name,
        "docs": "/docs",
        "health": "/api/health",
    }
