import { useState } from 'react';
import { BookOpen, ChevronDown, ChevronUp, FileText, AlertTriangle } from 'lucide-react';

export default function SourceReferences({ sources = [], hasContext }) {
  const [expanded, setExpanded] = useState(false);

  if (hasContext === false || !sources || sources.length === 0) {
    if (hasContext === false) {
      return (
        <div className="unverified-banner">
          <AlertTriangle size={15} />
          <span>
            No matching study material found in ChromaDB above the similarity threshold.
            Upload relevant notes to verify answers from your knowledge base.
          </span>
        </div>
      );
    }
    return null;
  }

  // Group unique document + page citations for compact summary pills
  const uniqueLabels = [];
  const seen = new Set();
  for (const src of sources) {
    const label = src.page_number
      ? `${src.document_name} · p.${src.page_number}`
      : src.document_name;
    if (!seen.has(label)) {
      seen.add(label);
      uniqueLabels.push({ label, score: src.similarity_score, subject: src.subject });
    }
  }

  return (
    <div className="sources-container">
      <button
        type="button"
        className="sources-toggle"
        onClick={() => setExpanded((prev) => !prev)}
      >
        <div className="sources-toggle-left">
          <BookOpen size={14} />
          <span>
            {sources.length} source reference{sources.length === 1 ? '' : 's'}
          </span>
          <div className="source-pills">
            {uniqueLabels.slice(0, 3).map((item) => (
              <span key={item.label} className="source-pill">
                <FileText size={11} />
                {item.label}
              </span>
            ))}
            {uniqueLabels.length > 3 && (
              <span className="source-pill muted">+{uniqueLabels.length - 3} more</span>
            )}
          </div>
        </div>
        {expanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
      </button>

      {expanded && (
        <div className="sources-list">
          {sources.map((src, idx) => {
            const pct = Math.round((src.similarity_score || 0) * 100);
            return (
              <div
                key={`${src.document_id}-${src.chunk_index}-${idx}`}
                className="source-card"
              >
                <div className="source-card-header">
                  <div className="source-card-title">
                    <FileText size={14} />
                    <strong>{src.document_name}</strong>
                    {src.page_number && (
                      <span className="source-meta-tag">Page {src.page_number}</span>
                    )}
                    <span className="source-meta-tag">Chunk #{src.chunk_index + 1}</span>
                    <span className="source-subject-tag">{src.subject}</span>
                  </div>
                  <div className="source-score">
                    <div className="score-bar">
                      <div className="score-bar-fill" style={{ width: `${pct}%` }} />
                    </div>
                    <span>{pct}% match</span>
                  </div>
                </div>
                <p className="source-snippet">"{src.snippet}"</p>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
