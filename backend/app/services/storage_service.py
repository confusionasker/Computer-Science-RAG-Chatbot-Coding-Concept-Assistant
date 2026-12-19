"""SQLite persistence for document metadata and multi-turn chat conversations."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import List, Optional

from app.schemas.chat_schema import (
    ConversationDetail,
    ConversationSummary,
    DocumentRecord,
    MessageRecord,
    SourceReference,
)
from app.utils.helpers import make_conversation_title, utc_now_iso


class StorageService:
    """Thread-safe SQLite store for documents, conversations, and messages."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    file_hash TEXT NOT NULL UNIQUE,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    subject TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    has_context INTEGER,
                    model TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, created_at);
                """
            )

    # ------------------------------------------------------------------
    # Document Registry Operations
    # ------------------------------------------------------------------

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ?",
                (file_hash,),
            ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document(self, document_id: str) -> Optional[tuple[DocumentRecord, str]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_document(row), str(row["stored_path"])

    def add_document(self, record: DocumentRecord, stored_path: str) -> DocumentRecord:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, filename, stored_path, subject, file_type,
                    file_size_bytes, file_hash, page_count, chunk_count, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.document_id,
                    record.filename,
                    stored_path,
                    record.subject,
                    record.file_type,
                    record.file_size_bytes,
                    record.file_hash,
                    record.page_count,
                    record.chunk_count,
                    record.uploaded_at,
                ),
            )
        return record

    def list_documents(self, subject: Optional[str] = None) -> List[DocumentRecord]:
        with self._lock, self._connect() as conn:
            if subject and subject.strip() and subject.strip().lower() != "all":
                rows = conn.execute(
                    "SELECT * FROM documents WHERE subject = ? ORDER BY uploaded_at DESC",
                    (subject.strip(),),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def delete_document(self, document_id: str) -> Optional[str]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT stored_path FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
            return str(row["stored_path"])

    def count_documents(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
        return int(row["cnt"]) if row else 0

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            document_id=row["document_id"],
            filename=row["filename"],
            subject=row["subject"],
            file_type=row["file_type"],
            file_size_bytes=int(row["file_size_bytes"]),
            file_hash=row["file_hash"],
            page_count=int(row["page_count"]),
            chunk_count=int(row["chunk_count"]),
            uploaded_at=row["uploaded_at"],
        )

    # ------------------------------------------------------------------
    # Conversation & Message Operations
    # ------------------------------------------------------------------

    def ensure_conversation(
        self,
        conversation_id: Optional[str],
        first_message: str,
        subject: Optional[str] = None,
    ) -> str:
        now = utc_now_iso()
        if conversation_id:
            with self._lock, self._connect() as conn:
                existing = conn.execute(
                    "SELECT conversation_id FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                if existing:
                    return conversation_id

        cid = conversation_id or str(uuid.uuid4())
        title = make_conversation_title(first_message)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, title, subject, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cid, title, subject, now, now),
            )
        return cid

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        sources: Optional[List[SourceReference]] = None,
        has_context: Optional[bool] = None,
        model: Optional[str] = None,
    ) -> MessageRecord:
        message_id = str(uuid.uuid4())
        now = utc_now_iso()
        sources_list = sources or []
        sources_json = json.dumps([s.model_dump() for s in sources_list])
        has_ctx_int = None if has_context is None else (1 if has_context else 0)

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    message_id, conversation_id, role, content, sources_json, has_context, model, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (message_id, conversation_id, role, content, sources_json, has_ctx_int, model, now),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )

        return MessageRecord(
            message_id=message_id,
            conversation_id=conversation_id,
            role=role,
            content=content,
            sources=sources_list,
            has_context=has_context,
            model=model,
            created_at=now,
        )

    def get_recent_history(self, conversation_id: str, max_turns: int = 6) -> List[dict]:
        limit = max(1, max_turns * 2)
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (conversation_id, limit),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def list_conversations(self) -> List[ConversationSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.conversation_id, c.title, c.subject, c.created_at, c.updated_at,
                    COUNT(m.message_id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON c.conversation_id = m.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC
                """
            ).fetchall()
        return [
            ConversationSummary(
                conversation_id=r["conversation_id"],
                title=r["title"],
                subject=r["subject"],
                message_count=int(r["message_count"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def get_conversation(self, conversation_id: str) -> Optional[ConversationDetail]:
        with self._lock, self._connect() as conn:
            conv = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if not conv:
                return None
            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()

        messages: List[MessageRecord] = []
        for r in msg_rows:
            raw_sources = json.loads(r["sources_json"] or "[]")
            parsed_sources = [SourceReference(**s) for s in raw_sources]
            has_ctx = None if r["has_context"] is None else bool(r["has_context"])
            messages.append(
                MessageRecord(
                    message_id=r["message_id"],
                    conversation_id=r["conversation_id"],
                    role=r["role"],
                    content=r["content"],
                    sources=parsed_sources,
                    has_context=has_ctx,
                    model=r["model"],
                    created_at=r["created_at"],
                )
            )

        return ConversationDetail(
            conversation_id=conv["conversation_id"],
            title=conv["title"],
            subject=conv["subject"],
            messages=messages,
            created_at=conv["created_at"],
            updated_at=conv["updated_at"],
        )

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            )
            return cursor.rowcount > 0

    def clear_all_conversations(self) -> int:
        with self._lock, self._connect() as conn:
            cursor = conn.execute("DELETE FROM conversations")
            return cursor.rowcount
