# Computer Science RAG Chatbot – Coding & Concept Assistant

A full-stack, domain-specific **Retrieval-Augmented Generation (RAG)** chatbot built with **FastAPI**, **ChromaDB**, **Sentence Transformers**, **Ollama (Llama 3.2)**, and **React.js**.

It enables Computer Science students to upload study materials (PDF, DOCX, TXT) and ask contextual, beginner-friendly questions across **DSA, Python, C/C++, Java, OOP, DBMS, Operating Systems, Computer Networks, Software Engineering, and AI/ML** — with verified document and page-number citations.

---

## Architecture

```text
React Frontend (Vite)
        │  REST API (/api/*)
        ▼
FastAPI Backend
  ├── POST /api/upload        ──► DocumentLoader (PDF/DOCX/TXT) ──► TextChunker ──► EmbeddingService ──► ChromaDB (persistent)
  ├── GET  /api/documents     ──► SQLite Metadata Registry
  ├── DELETE /api/documents/x ──► Removes file + SQLite record + ChromaDB vectors
  ├── POST /api/chat          ──► Query Contextualization ──► ChromaDB Cosine Search ──► LLMService (Ollama / OpenAI-compatible)
  ├── GET  /api/conversations ──► Persistent multi-turn chat history
  ├── DELETE /api/chat/history
  ├── POST /api/evaluate      ──► Retrieval evaluation (Hit Rate@K, MRR)
  └── GET  /api/health        ──► ChromaDB, Embeddings, & LLM diagnostics
```

---

## Project Structure

```text
Computer-Science-RAG-Chatbot-Coding-Concept-Assistant/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, CORS, lifecycle, /api/health
│   │   ├── config.py                # Env settings & CS subject list
│   │   ├── dependencies.py          # Shared service container
│   │   ├── routes/
│   │   │   ├── chat.py              # /api/chat, conversations, history, /api/evaluate
│   │   │   ├── upload.py            # /api/upload + ingestion pipeline
│   │   │   └── documents.py         # /api/documents, /api/subjects, DELETE
│   │   ├── services/
│   │   │   ├── document_loader.py   # PDF, TXT, DOCX text & page extraction
│   │   │   ├── text_chunker.py      # Recursive boundary-aware overlapping chunker
│   │   │   ├── embedding_service.py # Configurable Sentence Transformers embeddings
│   │   │   ├── chroma_service.py    # Persistent ChromaDB cosine vector store
│   │   │   ├── retrieval_service.py # Follow-up aware search, thresholding & evaluation
│   │   │   ├── llm_service.py       # Ollama & OpenAI-compatible LLM integration
│   │   │   └── storage_service.py   # SQLite store for docs & chat history
│   │   ├── schemas/
│   │   │   └── chat_schema.py       # Pydantic request/response models
│   │   └── utils/
│   │       └── helpers.py           # Sanitization, SHA-256 hashing, text cleaning
│   ├── data/
│   │   ├── sample_notes/            # Starter CS study notes for quick testing
│   │   └── uploads/                 # Stored uploaded documents
│   ├── chroma_db/                   # Persistent ChromaDB storage
│   ├── tests/
│   │   └── test_rag_pipeline.py     # Pytest end-to-end tests
│   ├── seed_sample_notes.py         # Script to ingest starter CS notes
│   ├── evaluate_rag.py              # Retrieval benchmark script (Hit Rate@K, MRR)
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Sidebar.jsx
│   │   │   ├── ChatView.jsx
│   │   │   ├── MessageBubble.jsx
│   │   │   ├── SourceReferences.jsx
│   │   │   ├── MarkdownContent.jsx
│   │   │   └── KnowledgeBaseView.jsx
│   │   ├── services/
│   │   │   └── api.js
│   │   ├── styles/
│   │   │   └── index.css
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── .gitignore
└── README.md
```

---

## Key Features

- **Document Ingestion Pipeline**: Upload multiple `.pdf`, `.docx`, or `.txt` files with strict extension/size validation, filename sanitization, SHA-256 duplicate protection, text cleaning, page-number preservation, and table extraction for DOCX.
- **Persistent ChromaDB Vector Store**: Dedicated `cs_knowledge_base` collection with cosine similarity, configurable `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `SIMILARITY_THRESHOLD`, metadata filtering by CS subject, and full vector cleanup on delete.
- **Grounded RAG Answers**: Prioritizes retrieved study material over general knowledge and explicitly warns when no matching study material is found — never fabricates citations.
- **Beginner-Friendly & Coding Assistant Modes**: Simple definition → detailed explanation → practical example → code example (Python/C/C++/Java) → output explanation → real-world uses & Big-O complexity.
- **Context-Aware Multi-Turn Chat**: Persists conversations in SQLite, supports follow-up questions with query contextualization, and allows clearing single or all conversations.
- **Pluggable LLM Provider**: Defaults to local **Ollama** (`llama3.2`), switchable to any OpenAI-compatible API via environment variables.
- **Modern React UI**: Responsive ChatGPT-like dark interface with conversation sidebar, subject filter, Beginner Mode toggle, Markdown + copyable code blocks, expandable source reference cards with similarity meters, drag-and-drop uploads, and live backend health status.

---

## Setup Instructions

### Prerequisites

- **Python 3.10+** (tested on Python 3.12)
- **Node.js 18+** & **npm**
- **Ollama** (for local LLM inference): https://ollama.com/download

### 1. Install and Start Ollama

```bash
ollama pull llama3.2
ollama serve
```

> You can use any compatible local model by changing `OLLAMA_MODEL` in `backend/.env` (e.g., `llama3.1`, `mistral`, `qwen2.5-coder`).

### 2. Backend Setup

```bash
cd backend

# Create and activate virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment configuration
cp .env.example .env
```

*(Optional)* Ingest the bundled starter Computer Science notes into ChromaDB:

```bash
python seed_sample_notes.py
```

*(Optional)* Run the retrieval evaluation script:

```bash
python evaluate_rag.py
```

Start the FastAPI backend server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive Swagger docs are available at: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application in your browser at: `http://localhost:5173`

*(The Vite dev server automatically proxies `/api/*` requests to `http://127.0.0.1:8000`.)*

---

## Switching LLM Providers (Mistral Local / Ollama / API)

You can switch providers from the **LLM Provider** dropdown in the React sidebar (no restart needed), per request via `"llm_provider"` in `POST /api/chat`, or by editing `backend/.env`:

```env
# Choose: "mistral_local", "ollama", or "openai_compatible"
LLM_PROVIDER=mistral_local

# Mistral Local (Ollama-compatible server)
MISTRAL_LOCAL_URL=http://122.163.121.176:3041
MISTRAL_LOCAL_MODEL=mistral-small:24b

# Local Ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2

# Optional OpenAI-compatible API
OPENAI_API_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY=your_api_key_here
OPENAI_MODEL=gpt-4o-mini
```

API keys stay strictly in `backend/.env` and are never exposed to the frontend.

---

## REST API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Check backend, ChromaDB, embedding model, and LLM status |
| `POST` | `/api/upload` | Upload PDF, TXT, or DOCX (`files` or `file` + `subject` form field) |
| `GET` | `/api/documents` | List uploaded documents (optional `?subject=` filter) |
| `GET` | `/api/subjects` | List CS subjects with document counts |
| `DELETE` | `/api/documents/{document_id}` | Delete document file, metadata, and ChromaDB vectors |
| `POST` | `/api/chat` | Ask a CS question grounded in ChromaDB |
| `GET` | `/api/conversations` | List saved conversations |
| `GET` | `/api/conversations/{conversation_id}` | Get messages for a conversation |
| `DELETE` | `/api/conversations/{conversation_id}` | Delete a single conversation |
| `DELETE` | `/api/chat/history` | Clear all history (or pass `?conversation_id=`) |
| `POST` | `/api/evaluate` | Evaluate retrieval Hit Rate@K and MRR on labeled cases |

### Postman Example: `POST /api/chat`

```json
{
  "message": "Explain Binary Search with a Python example and time complexity.",
  "subject": "Data Structures and Algorithms",
  "beginner_mode": true
}
```

### Postman Example: `POST /api/upload`

- Body type: `form-data`
- Key `files` (type: File): select `notes.pdf`
- Key `subject` (type: Text): `Operating Systems`

---

## Running Automated Tests

```bash
cd backend
pytest -v
```

---

## Security Notes

- Uploaded files are validated by extension and size limit (`MAX_FILE_SIZE_MB`).
- Filenames are sanitized against path traversal and Windows reserved names.
- Duplicate files are ignored using SHA-256 content hashes.
- User-submitted code is **never executed** on the server — the assistant analyzes and dry-runs it instead.
- All secrets remain in `backend/.env` (excluded via `.gitignore`).
