import { useRef, useState } from 'react';
import {
  Upload,
  FileText,
  Trash2,
  CheckCircle2,
  AlertCircle,
  CopyCheck,
  Database,
  RefreshCw,
} from 'lucide-react';
import {
  CS_SUBJECTS,
  formatBytes,
  formatRelativeDate,
  uploadDocuments,
} from '../services/api.js';

export default function KnowledgeBaseView({
  documents,
  totalChunks,
  onDocumentsChanged,
  onDeleteDocument,
  isLoading,
}) {
  const fileInputRef = useRef(null);
  const [uploadSubject, setUploadSubject] = useState('Data Structures and Algorithms');
  const [filterSubject, setFilterSubject] = useState('All Subjects');
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadFeedback, setUploadFeedback] = useState([]);
  const [uploadError, setUploadError] = useState('');
  const [deletingId, setDeletingId] = useState(null);

  const handleFiles = async (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    setUploading(true);
    setUploadError('');
    setUploadFeedback([]);

    try {
      const response = await uploadDocuments(files, uploadSubject);
      setUploadFeedback(response.results || []);
      await onDocumentsChanged();
    } catch (err) {
      setUploadError(err.message || 'Upload failed.');
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files?.length) {
      handleFiles(e.dataTransfer.files);
    }
  };

  const handleDelete = async (doc) => {
    const confirmed = window.confirm(
      `Delete "${doc.filename}" and remove all ${doc.chunk_count} vectors from ChromaDB?`
    );
    if (!confirmed) return;

    setDeletingId(doc.document_id);
    try {
      await onDeleteDocument(doc.document_id);
    } finally {
      setDeletingId(null);
    }
  };

  const filteredDocs =
    filterSubject === 'All Subjects'
      ? documents
      : documents.filter((d) => d.subject === filterSubject);

  const usedSubjects = ['All Subjects', ...new Set(documents.map((d) => d.subject))];

  return (
    <div className="kb-view">
      <div className="kb-header">
        <div>
          <h1>Knowledge Base Manager</h1>
          <p>
            Upload Computer Science textbooks, lecture PDFs, DOCX guides, or TXT notes.
            Content is cleaned, chunked, embedded, and persisted in ChromaDB.
          </p>
        </div>
        <div className="kb-stats">
          <div className="stat-chip">
            <FileText size={14} />
            <span>{documents.length} Documents</span>
          </div>
          <div className="stat-chip">
            <Database size={14} />
            <span>{totalChunks} Chunks</span>
          </div>
        </div>
      </div>

      <section className="upload-panel">
        <div className="upload-controls-row">
          <label htmlFor="upload-subject-select">Assign CS Subject</label>
          <select
            id="upload-subject-select"
            className="subject-select inline-select"
            value={uploadSubject}
            onChange={(e) => setUploadSubject(e.target.value)}
            disabled={uploading}
          >
            {CS_SUBJECTS.map((subj) => (
              <option key={subj} value={subj}>
                {subj}
              </option>
            ))}
          </select>
        </div>

        <div
          className={`dropzone ${dragActive ? 'drag-active' : ''} ${uploading ? 'uploading' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={handleDrop}
          onClick={() => !uploading && fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => e.key === 'Enter' && !uploading && fileInputRef.current?.click()}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.txt,.docx"
            multiple
            hidden
            onChange={(e) => handleFiles(e.target.files)}
          />
          <div className="dropzone-icon">
            {uploading ? <RefreshCw size={24} className="spin" /> : <Upload size={24} />}
          </div>
          <h3>
            {uploading
              ? 'Extracting, chunking & storing embeddings in ChromaDB...'
              : 'Drop PDF, DOCX, or TXT files here, or click to browse'}
          </h3>
          <p>Duplicate content is automatically detected via SHA-256 hash. Max 20 MB per file.</p>
        </div>

        {uploadError && (
          <div className="error-toast mt-12">
            <AlertCircle size={15} />
            <span>{uploadError}</span>
          </div>
        )}

        {uploadFeedback.length > 0 && (
          <div className="upload-results">
            {uploadFeedback.map((item, idx) => (
              <div
                key={`${item.filename}-${idx}`}
                className={`upload-result-row result-${item.status}`}
              >
                {item.status === 'uploaded' && <CheckCircle2 size={15} />}
                {item.status === 'duplicate' && <CopyCheck size={15} />}
                {item.status === 'error' && <AlertCircle size={15} />}
                <div>
                  <strong>{item.filename}</strong>
                  <span> — {item.message}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      <section className="docs-section">
        <div className="docs-header-row">
          <h2>Uploaded Study Materials ({filteredDocs.length})</h2>
          <div className="subject-chips">
            {usedSubjects.map((subj) => (
              <button
                key={subj}
                type="button"
                className={`filter-chip ${filterSubject === subj ? 'active' : ''}`}
                onClick={() => setFilterSubject(subj)}
              >
                {subj}
              </button>
            ))}
          </div>
        </div>

        {isLoading ? (
          <div className="docs-empty">Loading documents...</div>
        ) : filteredDocs.length === 0 ? (
          <div className="docs-empty">
            <Database size={32} />
            <p>No documents uploaded yet. Add study notes above to power RAG retrieval.</p>
          </div>
        ) : (
          <div className="docs-grid">
            {filteredDocs.map((doc) => (
              <div key={doc.document_id} className="doc-card">
                <div className="doc-card-top">
                  <span className={`file-badge badge-${doc.file_type}`}>
                    {doc.file_type.toUpperCase()}
                  </span>
                  <button
                    type="button"
                    className="doc-delete-btn"
                    onClick={() => handleDelete(doc)}
                    disabled={deletingId === doc.document_id}
                    title="Delete document and vectors"
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
                <h3 className="doc-title" title={doc.filename}>
                  {doc.filename}
                </h3>
                <span className="doc-subject">{doc.subject}</span>
                <div className="doc-meta-row">
                  <span>{doc.page_count} page{doc.page_count === 1 ? '' : 's'}</span>
                  <span>·</span>
                  <span>{doc.chunk_count} chunks</span>
                  <span>·</span>
                  <span>{formatBytes(doc.file_size_bytes)}</span>
                </div>
                <div className="doc-date">Added {formatRelativeDate(doc.uploaded_at)}</div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
