"""Chat, conversation history, and retrieval evaluation endpoints."""

from __future__ import annotations

import logging
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.dependencies import ServiceContainer, get_services
from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationSummary,
    DeleteResponse,
    EvaluationRequest,
    EvaluationResponse,
)
from app.services.chroma_service import ChromaServiceError
from app.services.embedding_service import EmbeddingServiceError
from app.services.llm_service import LLMServiceError
from app.utils.helpers import normalize_subject

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    services: ServiceContainer = Depends(get_services),
) -> ChatResponse:
    """Answer a Computer Science question grounded in ChromaDB study materials."""
    question = payload.message.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    subject_filter: Optional[str] = None
    if payload.subject and payload.subject.strip() and payload.subject.strip().lower() != "all":
        subject_filter = normalize_subject(payload.subject)

    # Ensure conversation exists and fetch recent history before adding current turn
    conversation_id = services.storage.ensure_conversation(
        conversation_id=payload.conversation_id,
        first_message=question,
        subject=subject_filter,
    )
    history = services.storage.get_recent_history(
        conversation_id=conversation_id,
        max_turns=services.settings.max_history_turns,
    )

    try:
        retrieval_output = services.retrieval.retrieve(
            question=question,
            history=history,
            subject=subject_filter,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
        )
    except (EmbeddingServiceError, ChromaServiceError) as exc:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Knowledge base retrieval failed: {exc}",
        ) from exc

    context_block = services.retrieval.format_context_block(retrieval_output.chunks)
    has_context = len(retrieval_output.chunks) > 0

    resolved_mode = services.llm.resolve_chat_mode(payload.chat_mode)
    try:
        active_provider, _, active_model = services.llm.get_provider_target(payload.llm_provider)
        answer = await services.llm.generate_answer(
            question=question,
            context_block=context_block,
            history=history,
            beginner_mode=payload.beginner_mode,
            subject_filter=subject_filter,
            provider_override=payload.llm_provider,
            chat_mode=resolved_mode,
        )
    except LLMServiceError as exc:
        logger.error("LLM generation failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    # Persist both turns only after generation succeeds
    services.storage.add_message(
        conversation_id=conversation_id,
        role="user",
        content=question,
    )
    assistant_msg = services.storage.add_message(
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        sources=retrieval_output.sources,
        has_context=has_context,
        model=active_model,
    )

    return ChatResponse(
        conversation_id=conversation_id,
        message_id=assistant_msg.message_id,
        answer=answer,
        sources=retrieval_output.sources,
        has_context=has_context,
        chat_mode=resolved_mode,
        provider=active_provider,
        model=active_model,
        retrieval_stats=retrieval_output.stats,
        created_at=assistant_msg.created_at,
    )


@router.get("/llm/providers")
async def list_llm_providers(
    services: ServiceContainer = Depends(get_services),
) -> dict:
    """List available switchable LLM providers, chat modes, and configured defaults."""
    return {
        "default_provider": services.llm.provider,
        "default_chat_mode": services.llm.resolve_chat_mode(),
        "chat_modes": [
            {
                "id": "cs_expert",
                "label": "CS Expert + RAG",
                "description": "Prioritizes local ChromaDB notes and also answers any CS question accurately.",
            },
            {
                "id": "rag_only",
                "label": "RAG Only (Notes)",
                "description": "Answers strictly from your uploaded ChromaDB study materials only.",
            },
        ],
        "providers": services.llm.get_available_providers(),
    }


@router.get("/conversations", response_model=List[ConversationSummary])
async def list_conversations(
    services: ServiceContainer = Depends(get_services),
) -> List[ConversationSummary]:
    """List saved conversations ordered by most recently updated."""
    return services.storage.list_conversations()


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: str,
    services: ServiceContainer = Depends(get_services),
) -> ConversationDetail:
    """Return full message history for a specific conversation."""
    conv = services.storage.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' was not found.",
        )
    return conv


@router.delete("/conversations/{conversation_id}", response_model=DeleteResponse)
async def delete_conversation(
    conversation_id: str,
    services: ServiceContainer = Depends(get_services),
) -> DeleteResponse:
    """Delete a single conversation and its messages."""
    deleted = services.storage.delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' was not found.",
        )
    return DeleteResponse(
        success=True,
        message="Conversation deleted successfully.",
        deleted_id=conversation_id,
    )


@router.delete("/chat/history", response_model=DeleteResponse)
async def clear_chat_history(
    conversation_id: Optional[str] = Query(
        default=None,
        description="If provided, clears only that conversation; otherwise clears all chat history.",
    ),
    services: ServiceContainer = Depends(get_services),
) -> DeleteResponse:
    """Clear conversation history (either a single conversation or all conversations)."""
    if conversation_id:
        deleted = services.storage.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation '{conversation_id}' was not found.",
            )
        return DeleteResponse(
            success=True,
            message="Cleared selected conversation history.",
            deleted_id=conversation_id,
        )

    removed_count = services.storage.clear_all_conversations()
    return DeleteResponse(
        success=True,
        message=f"Cleared {removed_count} conversation(s) from chat history.",
    )


@router.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_retrieval(
    payload: EvaluationRequest,
    services: ServiceContainer = Depends(get_services),
) -> EvaluationResponse:
    """Evaluate semantic retrieval accuracy (Hit Rate@K, MRR) against labeled test cases."""
    try:
        return services.retrieval.evaluate(
            cases=payload.cases,
            top_k=payload.top_k,
            similarity_threshold=payload.similarity_threshold,
        )
    except (EmbeddingServiceError, ChromaServiceError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Evaluation failed: {exc}",
        ) from exc
