"""Automated tests for document processing, chunking, ChromaDB, and FastAPI routes."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock

import pytest
from docx import Document as DocxDocument
from fastapi.testclient import TestClient

from app.config import Settings
from app.dependencies import get_services, init_services
from app.main import app
from app.services.document_loader import DocumentLoader
from app.services.text_chunker import TextChunker
from app.utils.helpers import clean_extracted_text, normalize_subject, sanitize_filename


class FakeEmbeddingService:
    """Deterministic lightweight bag-of-keywords embedding for fast offline unit tests."""

    VOCAB = [
        "binary", "search", "sorted", "array", "complexity", "stack", "queue",
        "acid", "transaction", "database", "atomicity", "normalization", "sql",
        "deadlock", "coffman", "process", "thread", "mutex", "tcp", "udp", "network",
        "python", "oop", "inheritance", "polymorphism", "list", "mutable",
    ]

    def __init__(self) -> None:
        self.model_name = "fake-test-embedder"
        self.device = "cpu"
        self.is_loaded = True

    def _vec(self, text: str) -> List[float]:
        lower = text.lower()
        raw = [float(lower.count(word)) for word in self.VOCAB]
        norm = math.sqrt(sum(v * v for v in raw))
        if norm == 0.0:
            return [0.0] * len(self.VOCAB)
        return [v / norm for v in raw]

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._vec(query)

    def get_status(self) -> dict:
        return {"model": self.model_name, "loaded": True, "dimension": len(self.VOCAB)}


def test_sanitize_filename_prevents_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert sanitize_filename("OS Notes (Unit 1)!.docx") == "OS_Notes_Unit_1_.docx"
    assert sanitize_filename("CON.txt") == "file_CON.txt"


def test_normalize_subject_aliases() -> None:
    assert normalize_subject("dsa") == "Data Structures and Algorithms"
    assert normalize_subject("DBMS") == "Database Management Systems"
    assert normalize_subject("os") == "Operating Systems"
    assert normalize_subject("") == "General Computer Science"


def test_clean_and_chunk_text() -> None:
    raw = "Binary   search is an algo-\nrithm for sorted arrays.\n\n\n\nIt runs in O(log n) time."
    cleaned = clean_extracted_text(raw)
    assert "algorithm" in cleaned
    assert "\n\n\n" not in cleaned

    chunker = TextChunker(chunk_size=120, chunk_overlap=25)
    pieces = chunker.split_text((cleaned + " ") * 8)
    assert len(pieces) >= 2
    assert all(len(p) <= 120 for p in pieces)


def test_docx_loader_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "sample.docx"
    doc = DocxDocument()
    doc.add_paragraph("ACID properties ensure reliable database transactions.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Property"
    table.cell(0, 1).text = "Meaning"
    table.cell(1, 0).text = "Atomicity"
    table.cell(1, 1).text = "All or nothing"
    doc.save(str(docx_path))

    loaded = DocumentLoader.load(docx_path)
    assert loaded.file_type == "docx"
    assert "ACID properties" in loaded.pages[0].text
    assert "Atomicity | All or nothing" in loaded.pages[0].text


@pytest.fixture()
def test_client(tmp_path: Path):
    cfg = Settings(
        upload_dir=str(tmp_path / "uploads"),
        database_path=str(tmp_path / "test.db"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_cs_kb",
        similarity_threshold=0.25,
    )
    services = init_services(cfg)
    fake_emb = FakeEmbeddingService()
    services.embeddings = fake_emb
    services.retrieval.embedding_service = fake_emb
    services.llm.generate_answer = AsyncMock(
        return_value="Grounded test answer citing [dsa.txt, p. 1]."
    )
    services.llm.check_health = AsyncMock(
        return_value={"provider": "ollama", "model": "llama3.2", "status": "ok"}
    )
    app.dependency_overrides[get_services] = lambda: services
    try:
        with TestClient(app) as client:
            yield client, services
    finally:
        app.dependency_overrides.clear()


def test_end_to_end_upload_dedupe_retrieve_delete(test_client) -> None:
    client, _ = test_client

    # Health check
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["chromadb"]["vector_count"] == 0

    # Upload TXT
    dsa_content = (
        b"Binary search works on a sorted array and achieves O(log n) time complexity. "
        b"Stack uses LIFO and Queue uses FIFO."
    )
    upload_res = client.post(
        "/api/upload",
        data={"subject": "dsa"},
        files={"files": ("dsa.txt", dsa_content, "text/plain")},
    )
    assert upload_res.status_code == 200
    body = upload_res.json()
    assert body["uploaded_count"] == 1
    doc_id = body["results"][0]["document"]["document_id"]
    assert body["results"][0]["document"]["subject"] == "Data Structures and Algorithms"

    # Duplicate upload should be skipped
    dup_res = client.post(
        "/api/upload",
        data={"subject": "dsa"},
        files={"files": ("dsa_copy.txt", dsa_content, "text/plain")},
    )
    assert dup_res.status_code == 200
    assert dup_res.json()["duplicate_count"] == 1
    assert dup_res.json()["uploaded_count"] == 0

    # Unsupported extension rejected
    bad_res = client.post(
        "/api/upload",
        data={"subject": "dsa"},
        files={"files": ("malware.exe", b"nope", "application/octet-stream")},
    )
    assert bad_res.status_code == 400

    # List documents
    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    assert docs_res.json()["total"] == 1

    # Chat retrieves DSA source
    chat_res = client.post(
        "/api/chat",
        json={
            "message": "What is binary search complexity on a sorted array?",
            "subject": "Data Structures and Algorithms",
        },
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert chat_data["has_context"] is True
    assert chat_data["sources"][0]["document_name"] == "dsa.txt"
    conv_id = chat_data["conversation_id"]

    # Chat with mismatched subject returns empty context safely
    miss_res = client.post(
        "/api/chat",
        json={
            "message": "What is binary search?",
            "subject": "Operating Systems",
            "conversation_id": conv_id,
        },
    )
    assert miss_res.status_code == 200
    assert miss_res.json()["has_context"] is False
    assert miss_res.json()["sources"] == []

    # Clear history
    clear_res = client.delete(f"/api/chat/history?conversation_id={conv_id}")
    assert clear_res.status_code == 200
    assert client.get("/api/conversations").json() == []

    # Evaluation endpoint
    eval_res = client.post(
        "/api/evaluate",
        json={
            "cases": [
                {
                    "question": "Explain binary search sorted array",
                    "expected_documents": ["dsa.txt"],
                }
            ]
        },
    )
    assert eval_res.status_code == 200
    assert eval_res.json()["hit_rate"] == 1.0

    # Delete document removes Chroma vectors
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted_vectors"] >= 1
    assert client.get("/api/documents").json()["total"] == 0
    assert client.get("/api/health").json()["chromadb"]["vector_count"] == 0


def test_llm_provider_switch_case() -> None:
    from app.services.llm_service import LLMService, LLMServiceError

    cfg = Settings(
        llm_provider="mistral_local",
        mistral_local_url="http://122.163.121.176:3041",
        mistral_local_model="mistral-small:24b",
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="llama3.2",
        openai_api_base_url="https://api.openai.com/v1",
        openai_model="gpt-4o-mini",
    )
    svc = LLMService(cfg)

    assert svc.get_provider_target() == ("mistral_local", "http://122.163.121.176:3041", "mistral-small:24b")
    assert svc.get_provider_target("ollama") == ("ollama", "http://127.0.0.1:11434", "llama3.2")
    assert svc.get_provider_target("openai_compatible") == (
        "openai_compatible",
        "https://api.openai.com/v1",
        "gpt-4o-mini",
    )
    with pytest.raises(LLMServiceError):
        svc.get_provider_target("unknown_provider")

    ids = [p["id"] for p in svc.get_available_providers()]
    assert "mistral_local" in ids
    assert "ollama" in ids

    # Chat mode prompt switching
    rag_only_empty = svc.build_system_prompt(has_context=False, beginner_mode=True, chat_mode="rag_only")
    assert "STRICT RAG ONLY" in rag_only_empty
    assert "Do NOT answer from general knowledge" in rag_only_empty

    cs_expert_empty = svc.build_system_prompt(has_context=False, beginner_mode=True, chat_mode="cs_expert")
    assert "CS EXPERT + RAG" in cs_expert_empty
    assert "general Computer Science knowledge" in cs_expert_empty
