"""CLI script for evaluating RAG semantic retrieval accuracy (Hit Rate@K & MRR).

Usage:
    cd backend
    python evaluate_rag.py
"""

from __future__ import annotations

from app.config import configure_logging, get_settings
from app.dependencies import init_services
from app.schemas.chat_schema import EvaluationCase

DEFAULT_EVAL_CASES = [
    EvaluationCase(
        question="What is the time complexity of Binary Search and how does it work?",
        expected_documents=["dsa_core_notes.txt"],
    ),
    EvaluationCase(
        question="Explain the difference between a stack and a queue with examples.",
        expected_documents=["dsa_core_notes.txt"],
    ),
    EvaluationCase(
        question="What are the ACID properties of database transactions?",
        expected_documents=["dbms_core_notes.txt"],
    ),
    EvaluationCase(
        question="Compare 2NF, 3NF, and BCNF in database normalization.",
        expected_documents=["dbms_core_notes.txt"],
    ),
    EvaluationCase(
        question="What are the four Coffman conditions required for a deadlock?",
        expected_documents=["operating_systems_notes.txt"],
    ),
    EvaluationCase(
        question="How does a process differ from a thread?",
        expected_documents=["operating_systems_notes.txt"],
    ),
    EvaluationCase(
        question="What is the difference between TCP and UDP?",
        expected_documents=["computer_networks_notes.txt"],
    ),
    EvaluationCase(
        question="Why should you avoid mutable default arguments in Python functions?",
        expected_documents=["python_oop_notes.txt"],
    ),
]


def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")
    services = init_services(settings)

    if services.chroma.count() == 0:
        print("ChromaDB is empty! Run `python seed_sample_notes.py` or upload documents first.")
        return

    report = services.retrieval.evaluate(
        cases=DEFAULT_EVAL_CASES,
        top_k=settings.top_k,
        similarity_threshold=0.0,
    )

    print("=== RAG Retrieval Evaluation Report ===")
    print(f"Total Cases       : {report.total_cases}")
    print(f"Hits@{settings.top_k}           : {report.hits}/{report.total_cases}")
    print(f"Hit Rate@{settings.top_k}       : {report.hit_rate * 100:.1f}%")
    print(f"MRR               : {report.mrr:.4f}")
    print(f"Avg Top Similarity: {report.avg_top_similarity:.4f}\n")

    for i, item in enumerate(report.results, start=1):
        status = "PASS" if item.hit else "MISS"
        print(f"{i}. [{status}] RR={item.reciprocal_rank:.2f} | Sim={item.top_similarity:.3f} | {item.question}")
        print(f"   Expected : {item.expected_documents}")
        print(f"   Retrieved: {item.retrieved_documents[:3]}")


if __name__ == "__main__":
    main()
