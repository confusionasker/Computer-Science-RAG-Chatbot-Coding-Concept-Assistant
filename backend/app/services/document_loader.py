"""Document loading and preprocessing for PDF, TXT, and DOCX files."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

from docx import Document as DocxDocument
from pypdf import PdfReader

from app.utils.helpers import clean_extracted_text

logger = logging.getLogger(__name__)


@dataclass
class ExtractedPage:
    """Cleaned text belonging to a single logical page of a document."""

    page_number: int
    text: str


@dataclass
class LoadedDocument:
    """Result of extracting and cleaning a document."""

    filename: str
    file_type: str
    page_count: int
    pages: List[ExtractedPage]


class DocumentExtractionError(Exception):
    """Raised when a document cannot be read or contains no extractable text."""


class DocumentLoader:
    """Extracts and preprocesses text from PDF, TXT, and DOCX study materials."""

    @staticmethod
    def load(file_path: Path, display_filename: str | None = None) -> LoadedDocument:
        """Load and clean text from a supported file path."""
        if not file_path.exists():
            raise DocumentExtractionError(f"File not found: {file_path}")

        suffix = file_path.suffix.lower()
        name = display_filename or file_path.name

        if suffix == ".pdf":
            pages = DocumentLoader._load_pdf(file_path)
        elif suffix == ".txt":
            pages = DocumentLoader._load_txt(file_path)
        elif suffix == ".docx":
            pages = DocumentLoader._load_docx(file_path)
        else:
            raise DocumentExtractionError(
                f"Unsupported file extension '{suffix}'. Allowed: .pdf, .txt, .docx."
            )

        cleaned_pages: List[ExtractedPage] = []
        for page in pages:
            cleaned = clean_extracted_text(page.text)
            if cleaned:
                cleaned_pages.append(ExtractedPage(page_number=page.page_number, text=cleaned))

        if not cleaned_pages:
            raise DocumentExtractionError(
                f"No readable text could be extracted from '{name}'. "
                "If it is a scanned PDF, please upload a text-based PDF, DOCX, or TXT file."
            )

        total_pages = max((p.page_number for p in pages), default=len(cleaned_pages))
        logger.info(
            "Extracted %d non-empty page(s) (total=%d) from '%s'",
            len(cleaned_pages),
            total_pages,
            name,
        )
        return LoadedDocument(
            filename=name,
            file_type=suffix.lstrip("."),
            page_count=total_pages,
            pages=cleaned_pages,
        )

    @staticmethod
    def _load_pdf(file_path: Path) -> List[ExtractedPage]:
        try:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:
                    raise DocumentExtractionError("PDF is password-protected and cannot be read.") from exc

            pages: List[ExtractedPage] = []
            for idx, page in enumerate(reader.pages, start=1):
                try:
                    raw_text = page.extract_text() or ""
                except Exception as exc:
                    logger.warning("Failed to extract text from page %d of %s: %s", idx, file_path.name, exc)
                    raw_text = ""
                pages.append(ExtractedPage(page_number=idx, text=raw_text))
            return pages
        except DocumentExtractionError:
            raise
        except Exception as exc:
            raise DocumentExtractionError(f"Failed to parse PDF '{file_path.name}': {exc}") from exc

    @staticmethod
    def _load_txt(file_path: Path) -> List[ExtractedPage]:
        raw_bytes = file_path.read_bytes()
        text = None
        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise DocumentExtractionError(f"Unable to decode text file '{file_path.name}'.")

        # Honor explicit form-feed page breaks if present
        if "\f" in text:
            segments = text.split("\f")
            return [ExtractedPage(page_number=i, text=seg) for i, seg in enumerate(segments, start=1)]

        return [ExtractedPage(page_number=1, text=text)]

    @staticmethod
    def _load_docx(file_path: Path) -> List[ExtractedPage]:
        try:
            doc = DocxDocument(str(file_path))
            blocks: List[str] = []

            for para in doc.paragraphs:
                txt = para.text.strip()
                if txt:
                    blocks.append(txt)

            # Also extract text inside tables (common in CS notes/comparison tables)
            for table in doc.tables:
                for row in table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    row_line = " | ".join(c for c in cells if c)
                    if row_line:
                        blocks.append(row_line)

            if not blocks:
                return []

            # Group logical pages roughly every ~2500 chars so long DOCX files have useful references
            pages: List[ExtractedPage] = []
            current_blocks: List[str] = []
            current_len = 0
            page_num = 1
            for block in blocks:
                current_blocks.append(block)
                current_len += len(block) + 1
                if current_len >= 2500:
                    pages.append(ExtractedPage(page_number=page_num, text="\n\n".join(current_blocks)))
                    current_blocks = []
                    current_len = 0
                    page_num += 1
            if current_blocks:
                pages.append(ExtractedPage(page_number=page_num, text="\n\n".join(current_blocks)))

            return pages
        except Exception as exc:
            raise DocumentExtractionError(f"Failed to parse DOCX '{file_path.name}': {exc}") from exc
