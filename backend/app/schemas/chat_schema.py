"""Pydantic request and response schemas."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """A single retrieved chunk cited in an AI response."""

    document_id: str
    document_name: str
    subject: str
    page_number: Optional[int] = None
    chunk_index: int
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    snippet: str


class RetrievalStats(BaseModel):
    """Diagnostics about semantic retrieval for a chat query."""

    top_k_requested: int
    similarity_threshold: float
    raw_candidates: int
    chunks_used: int
    subject_filter: Optional[str] = None
    search_query: str


class ChatRequest(BaseModel):
    """Incoming chat question."""

    message: str = Field(..., min_length=1, max_length=6000, description="User's CS question or code snippet")
    conversation_id: Optional[str] = Field(default=None, description="Existing conversation ID for follow-ups")
    subject: Optional[str] = Field(default=None, description="Optional CS subject metadata filter")
    beginner_mode: bool = Field(default=True, description="Include beginner-friendly structured explanation")
    llm_provider: Optional[str] = Field(
        default=None,
        description="Optional LLM provider switch: 'mistral_local', 'ollama', or 'openai_compatible'",
    )
    chat_mode: Optional[str] = Field(
        default=None,
        description="Chat mode: 'rag_only' (strict uploaded docs only) or 'cs_expert' (RAG + full CS knowledge)",
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class ChatResponse(BaseModel):
    """Structured answer returned to the frontend."""

    conversation_id: str
    message_id: str
    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    has_context: bool
    chat_mode: str = "cs_expert"
    provider: str
    model: str
    retrieval_stats: RetrievalStats
    created_at: str


class DocumentRecord(BaseModel):
    """Metadata record for an ingested study document."""

    document_id: str
    filename: str
    subject: str
    file_type: str
    file_size_bytes: int
    file_hash: str
    page_count: int
    chunk_count: int
    uploaded_at: str


class UploadResultItem(BaseModel):
    """Per-file ingestion outcome."""

    filename: str
    status: str  # "uploaded" | "duplicate" | "error"
    message: str
    document: Optional[DocumentRecord] = None


class UploadResponse(BaseModel):
    """Response from POST /api/upload."""

    results: List[UploadResultItem]
    uploaded_count: int
    duplicate_count: int
    error_count: int


class DocumentListResponse(BaseModel):
    """Response from GET /api/documents."""

    documents: List[DocumentRecord]
    total: int
    total_chunks: int


class DeleteResponse(BaseModel):
    """Generic deletion confirmation."""

    success: bool
    message: str
    deleted_id: Optional[str] = None
    deleted_vectors: int = 0


class MessageRecord(BaseModel):
    """Stored message in a conversation."""

    message_id: str
    conversation_id: str
    role: str  # "user" | "assistant"
    content: str
    sources: List[SourceReference] = Field(default_factory=list)
    has_context: Optional[bool] = None
    model: Optional[str] = None
    created_at: str


class ConversationSummary(BaseModel):
    """Sidebar conversation item."""

    conversation_id: str
    title: str
    subject: Optional[str] = None
    message_count: int
    created_at: str
    updated_at: str


class ConversationDetail(BaseModel):
    """Full conversation with history."""

    conversation_id: str
    title: str
    subject: Optional[str] = None
    messages: List[MessageRecord]
    created_at: str
    updated_at: str


class EvaluationCase(BaseModel):
    """Single retrieval benchmark test case."""

    question: str = Field(..., min_length=1)
    expected_documents: List[str] = Field(..., min_length=1, description="Expected document filename substrings")
    subject: Optional[str] = None


class EvaluationRequest(BaseModel):
    """Request payload for retrieval evaluation."""

    cases: List[EvaluationCase] = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    similarity_threshold: float = Field(default=0.0, ge=0.0, le=1.0)


class EvaluationCaseResult(BaseModel):
    """Evaluation outcome for one test case."""

    question: str
    expected_documents: List[str]
    retrieved_documents: List[str]
    hit: bool
    reciprocal_rank: float
    top_similarity: float


class EvaluationResponse(BaseModel):
    """Summary retrieval quality metrics."""

    total_cases: int
    hits: int
    hit_rate: float
    mrr: float
    avg_top_similarity: float
    results: List[EvaluationCaseResult]


class HealthResponse(BaseModel):
    """System health diagnostics."""

    status: str
    app_name: str
    chromadb: Dict[str, Any]
    embedding_model: Dict[str, Any]
    llm: Dict[str, Any]
    documents_count: int
    subjects_available: List[str]
