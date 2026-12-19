"""Recursive, boundary-aware text chunker with configurable size and overlap."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from app.services.document_loader import LoadedDocument


@dataclass
class TextChunk:
    """A single chunk ready for embedding and storage in ChromaDB."""

    chunk_id: str
    text: str
    metadata: Dict[str, str | int]


class TextChunker:
    """Splits extracted document pages into overlapping, semantically meaningful chunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._separators = ["\n\n", "\n```", "```\n", "\n", ". ", "; ", ", ", " "]

    def chunk_document(
        self,
        document: LoadedDocument,
        document_id: str,
        subject: str,
        file_hash: str,
        uploaded_at: str,
    ) -> List[TextChunk]:
        """Chunk every page of a LoadedDocument and attach rich metadata."""
        raw_pieces: List[tuple[int, str]] = []

        for page in document.pages:
            page_chunks = self.split_text(page.text)
            for piece in page_chunks:
                stripped = piece.strip()
                if len(stripped) >= 20:  # skip tiny noise fragments
                    raw_pieces.append((page.page_number, stripped))

        # Fallback if document had very short valid content (< 20 chars)
        if not raw_pieces and document.pages:
            combined = "\n\n".join(p.text for p in document.pages).strip()
            if combined:
                raw_pieces.append((document.pages[0].page_number, combined))

        total_chunks = len(raw_pieces)
        chunks: List[TextChunk] = []
        for idx, (page_number, text) in enumerate(raw_pieces):
            chunk_id = f"{document_id}_chunk_{idx:05d}"
            metadata: Dict[str, str | int] = {
                "document_id": document_id,
                "document_name": document.filename,
                "file_type": document.file_type,
                "file_hash": file_hash,
                "subject": subject,
                "page_number": int(page_number),
                "chunk_index": idx,
                "total_chunks": total_chunks,
                "uploaded_at": uploaded_at,
                "char_count": len(text),
            }
            chunks.append(TextChunk(chunk_id=chunk_id, text=text, metadata=metadata))

        return chunks

    def split_text(self, text: str) -> List[str]:
        """Recursively split text respecting paragraph, code, and sentence boundaries."""
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        splits = self._recursive_split(cleaned, self._separators)
        return self._merge_with_overlap(splits)

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            # Hard character slice as final fallback
            step = max(1, self.chunk_size - self.chunk_overlap)
            return [text[i : i + self.chunk_size] for i in range(0, len(text), step)]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep not in text:
            return self._recursive_split(text, remaining_seps)

        parts = text.split(sep)
        rejoined: List[str] = []
        for i, part in enumerate(parts):
            if not part:
                continue
            piece = part if i == 0 else f"{sep}{part}"
            if len(piece) <= self.chunk_size:
                rejoined.append(piece)
            else:
                rejoined.extend(self._recursive_split(piece, remaining_seps))
        return rejoined

    def _merge_with_overlap(self, pieces: List[str]) -> List[str]:
        chunks: List[str] = []
        current = ""

        for piece in pieces:
            candidate = f"{current}{piece}" if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current.strip():
                chunks.append(current.strip())

            # Carry overlap tail from previous chunk while avoiding splitting mid-word when easy
            if self.chunk_overlap > 0 and current:
                tail = current[-self.chunk_overlap :]
                space_idx = tail.find(" ")
                if 0 < space_idx < len(tail) // 2:
                    tail = tail[space_idx + 1 :]
                current = f"{tail}{piece}".lstrip()
            else:
                current = piece.lstrip()

            # If a single merged piece is still oversized, hard-slice it cleanly
            while len(current) > self.chunk_size:
                cut = current.rfind(" ", 0, self.chunk_size)
                if cut <= self.chunk_size // 2:
                    cut = self.chunk_size
                chunks.append(current[:cut].strip())
                overlap_start = max(0, cut - self.chunk_overlap)
                current = current[overlap_start:].lstrip()

        if current.strip():
            chunks.append(current.strip())

        return chunks
