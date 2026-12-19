"""Semantic retrieval service with follow-up context awareness and evaluation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import List, Optional

from app.schemas.chat_schema import (
    EvaluationCase,
    EvaluationCaseResult,
    EvaluationResponse,
    RetrievalStats,
    SourceReference,
)
from app.services.chroma_service import ChromaService
from app.services.embedding_service import EmbeddingService
from app.utils.helpers import make_snippet

logger = logging.getLogger(__name__)

_FOLLOW_UP_MARKERS = re.compile(
    r"\b(it|its|this|that|these|those|them|above|previous|same|example|dry run|"
    r"time complexity|space complexity|explain more|in java|in python|in c\+\+|in c|"
    r"compare|optimize|better way|line by line|code for it|why|how about)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievedChunk:
    """Internal representation of a retrieved chunk with full text and metadata."""

    chunk_id: str
    document_id: str
    document_name: str
    subject: str
    page_number: Optional[int]
    chunk_index: int
    similarity_score: float
    text: str


@dataclass
class RetrievalOutput:
    """Combined output of a retrieval pass."""

    chunks: List[RetrievedChunk]
    sources: List[SourceReference]
    stats: RetrievalStats


class RetrievalService:
    """Orchestrates query contextualization, embedding, ChromaDB search, and filtering."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        chroma_service: ChromaService,
        default_top_k: int = 5,
        default_threshold: float = 0.28,
        max_context_chars: int = 6000,
    ) -> None:
        self.embedding_service = embedding_service
        self.chroma_service = chroma_service
        self.default_top_k = default_top_k
        self.default_threshold = default_threshold
        self.max_context_chars = max_context_chars

    @staticmethod
    def build_search_query(question: str, history: List[dict]) -> str:
        """Enrich short follow-up questions with recent user topic for better retrieval."""
        q = (question or "").strip()
        if not history:
            return q

        is_short_followup = len(q.split()) <= 10 or bool(_FOLLOW_UP_MARKERS.search(q))
        if not is_short_followup:
            return q

        recent_user_msgs = [m["content"].strip() for m in history if m.get("role") == "user"]
        if not recent_user_msgs:
            return q

        last_topic = recent_user_msgs[-1][:240]
        return f"{last_topic} | Follow-up: {q}"

    def retrieve(
        self,
        question: str,
        history: Optional[List[dict]] = None,
        subject: Optional[str] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
    ) -> RetrievalOutput:
        """Embed the question and retrieve relevant chunks above the similarity threshold."""
        effective_top_k = top_k if top_k is not None else self.default_top_k
        effective_threshold = (
            similarity_threshold if similarity_threshold is not None else self.default_threshold
        )
        subject_filter = subject.strip() if subject and subject.strip() and subject.strip().lower() != "all" else None

        search_query = self.build_search_query(question, history or [])
        query_embedding = self.embedding_service.embed_query(search_query)

        raw_hits = self.chroma_service.query(
            query_embedding=query_embedding,
            top_k=effective_top_k,
            subject=subject_filter,
        )

        # If a strict subject filter returned nothing, keep empty so user knows no doc matched that subject
        kept_chunks: List[RetrievedChunk] = []
        used_chars = 0
        for hit in raw_hits:
            score = float(hit["similarity_score"])
            if score < effective_threshold:
                continue
            text = (hit["text"] or "").strip()
            if not text:
                continue
            if used_chars + len(text) > self.max_context_chars and kept_chunks:
                break

            meta = hit["metadata"]
            page_num = meta.get("page_number")
            chunk = RetrievedChunk(
                chunk_id=hit["chunk_id"],
                document_id=str(meta.get("document_id", "")),
                document_name=str(meta.get("document_name", "Unknown document")),
                subject=str(meta.get("subject", "General Computer Science")),
                page_number=int(page_num) if page_num is not None else None,
                chunk_index=int(meta.get("chunk_index", 0)),
                similarity_score=score,
                text=text,
            )
            kept_chunks.append(chunk)
            used_chars += len(text)

        sources = [
            SourceReference(
                document_id=c.document_id,
                document_name=c.document_name,
                subject=c.subject,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                similarity_score=c.similarity_score,
                snippet=make_snippet(c.text),
            )
            for c in kept_chunks
        ]

        stats = RetrievalStats(
            top_k_requested=effective_top_k,
            similarity_threshold=effective_threshold,
            raw_candidates=len(raw_hits),
            chunks_used=len(kept_chunks),
            subject_filter=subject_filter,
            search_query=search_query,
        )
        logger.info(
            "Retrieval complete | raw=%d | kept=%d | threshold=%.2f | subject=%s",
            stats.raw_candidates,
            stats.chunks_used,
            stats.similarity_threshold,
            stats.subject_filter or "All",
        )
        return RetrievalOutput(chunks=kept_chunks, sources=sources, stats=stats)

    @staticmethod
    def format_context_block(chunks: List[RetrievedChunk]) -> str:
        """Format retrieved chunks into a numbered, citable prompt context block."""
        if not chunks:
            return ""
        sections: List[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            page_label = f"Page {chunk.page_number}" if chunk.page_number is not None else "Page N/A"
            sections.append(
                f"[Source {idx}] Document: {chunk.document_name} | "
                f"Subject: {chunk.subject} | {page_label} | "
                f"Relevance: {chunk.similarity_score:.2f}\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(sections)

    def evaluate(
        self,
        cases: List[EvaluationCase],
        top_k: int = 5,
        similarity_threshold: float = 0.0,
    ) -> EvaluationResponse:
        """Evaluate retrieval accuracy using Hit Rate@K and Mean Reciprocal Rank (MRR)."""
        results: List[EvaluationCaseResult] = []
        hits = 0
        rr_sum = 0.0
        sim_sum = 0.0

        for case in cases:
            output = self.retrieve(
                question=case.question,
                subject=case.subject,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
            )
            retrieved_docs = [c.document_name for c in output.chunks]
            expected_lower = [e.lower() for e in case.expected_documents]

            rank = None
            seen = set()
            unique_retrieved_ordered = []
            for doc in retrieved_docs:
                if doc not in seen:
                    seen.add(doc)
                    unique_retrieved_ordered.append(doc)

            for idx, doc_name in enumerate(unique_retrieved_ordered, start=1):
                lower_name = doc_name.lower()
                if any(exp in lower_name for exp in expected_lower):
                    rank = idx
                    break

            is_hit = rank is not None
            rr = (1.0 / rank) if rank is not None else 0.0
            top_sim = output.chunks[0].similarity_score if output.chunks else 0.0

            if is_hit:
                hits += 1
            rr_sum += rr
            sim_sum += top_sim

            results.append(
                EvaluationCaseResult(
                    question=case.question,
                    expected_documents=case.expected_documents,
                    retrieved_documents=unique_retrieved_ordered,
                    hit=is_hit,
                    reciprocal_rank=round(rr, 4),
                    top_similarity=round(top_sim, 4),
                )
            )

        total = len(cases)
        return EvaluationResponse(
            total_cases=total,
            hits=hits,
            hit_rate=round(hits / total, 4) if total else 0.0,
            mrr=round(rr_sum / total, 4) if total else 0.0,
            avg_top_similarity=round(sim_sum / total, 4) if total else 0.0,
            results=results,
        )
