"""Utility helpers for filename sanitization, hashing, text cleaning, and formatting."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from app.config import CS_SUBJECTS

_FILENAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def utc_now_iso() -> str:
    """Return current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal and invalid chars."""
    raw_name = Path(filename or "document.txt").name
    normalized = unicodedata.normalize("NFKD", raw_name).encode("ascii", "ignore").decode("ascii")
    cleaned = _FILENAME_SAFE_RE.sub("_", normalized).strip("._ ")
    if not cleaned:
        cleaned = "document"

    path = Path(cleaned)
    stem = path.stem or "document"
    suffix = path.suffix.lower()

    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"file_{stem}"

    # Cap filename length while preserving extension
    max_stem = 120
    if len(stem) > max_stem:
        stem = stem[:max_stem]

    return f"{stem}{suffix}"


def compute_sha256_bytes(content: bytes) -> str:
    """Return SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(content).hexdigest()


def normalize_subject(subject: str | None) -> str:
    """Normalize and validate a Computer Science subject label."""
    if not subject or not subject.strip():
        return "General Computer Science"
    candidate = subject.strip()
    lower_map = {s.lower(): s for s in CS_SUBJECTS}
    if candidate.lower() in lower_map:
        return lower_map[candidate.lower()]
    # Allow concise aliases
    aliases = {
        "dsa": "Data Structures and Algorithms",
        "algorithms": "Data Structures and Algorithms",
        "data structures": "Data Structures and Algorithms",
        "python": "Python Programming",
        "c": "C and C++ Programming",
        "cpp": "C and C++ Programming",
        "c++": "C and C++ Programming",
        "c/c++": "C and C++ Programming",
        "java": "Java Programming",
        "oop": "Object-Oriented Programming",
        "oops": "Object-Oriented Programming",
        "dbms": "Database Management Systems",
        "sql": "Database Management Systems",
        "database": "Database Management Systems",
        "os": "Operating Systems",
        "cn": "Computer Networks",
        "networks": "Computer Networks",
        "networking": "Computer Networks",
        "se": "Software Engineering",
        "ai": "Artificial Intelligence and Machine Learning",
        "ml": "Artificial Intelligence and Machine Learning",
        "ai/ml": "Artificial Intelligence and Machine Learning",
        "machine learning": "Artificial Intelligence and Machine Learning",
    }
    return aliases.get(candidate.lower(), candidate)


def clean_extracted_text(text: str) -> str:
    """Clean and normalize text extracted from PDF, DOCX, or TXT files.

    Preserves paragraph breaks and code indentation where possible while removing
    null bytes, repeated control characters, and broken PDF line hyphenations.
    """
    if not text:
        return ""

    # Normalize Unicode and line endings
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove non-printable control chars except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix hyphenated words split across line breaks (e.g. "algo-\nrithm" -> "algorithm")
    text = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", text)

    # Collapse trailing spaces on lines and convert tabs to 4 spaces
    lines = [line.replace("\t", "    ").rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse excessive blank lines (3+ -> 2)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse excessive inline spaces ONLY when not leading indentation
    cleaned_lines = []
    for line in text.split("\n"):
        stripped_leading = line.lstrip(" ")
        indent_len = len(line) - len(stripped_leading)
        indent = " " * indent_len
        collapsed = re.sub(r" {2,}", " ", stripped_leading)
        cleaned_lines.append(f"{indent}{collapsed}")

    return "\n".join(cleaned_lines).strip()


def make_snippet(text: str, max_chars: int = 280) -> str:
    """Create a concise readable snippet from a chunk for source attribution."""
    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= max_chars:
        return compact
    truncated = compact[:max_chars].rsplit(" ", 1)[0]
    return f"{truncated}..."


def make_conversation_title(message: str, max_len: int = 52) -> str:
    """Derive a clean sidebar title from the first user message."""
    compact = re.sub(r"\s+", " ", (message or "").strip())
    if not compact:
        return "New Chat"
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rsplit(" ", 1)[0] + "..."


def format_file_size(size_bytes: int) -> str:
    """Human-readable file size."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"
