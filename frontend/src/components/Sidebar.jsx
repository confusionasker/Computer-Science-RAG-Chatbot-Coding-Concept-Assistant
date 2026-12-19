import {
  Plus,
  MessageSquare,
  Database,
  Trash2,
  X,
  GraduationCap,
  Cpu,
  Filter,
} from 'lucide-react';
import { CS_SUBJECTS, formatRelativeDate } from '../services/api.js';

export default function Sidebar({
  activeView,
  onSelectView,
  conversations,
  activeConversationId,
  onNewChat,
  onSelectConversation,
  onDeleteConversation,
  onClearAllHistory,
  selectedSubject,
  onSubjectChange,
  llmProviders,
  selectedProvider,
  onProviderChange,
  chatMode,
  onChatModeChange,
  beginnerMode,
  onToggleBeginnerMode,
  documentsCount,
  health,
  mobileOpen,
  onCloseMobile,
}) {
  const chromaOk = health?.chromadb?.status === 'ok';
  const llmStatus = health?.llm?.status;
  const llmReady = llmStatus === 'ok' || llmStatus === 'configured';
  const vectorCount = health?.chromadb?.vector_count ?? 0;

  let statusLabel = 'Checking services...';
  let statusDotClass = 'dot-warn';
  if (health) {
    if (chromaOk && llmReady) {
      statusLabel = `Ready · ${vectorCount} vectors`;
      statusDotClass = 'dot-ok';
    } else if (chromaOk && !llmReady) {
      statusLabel = `LLM ${llmStatus || 'offline'}`;
      statusDotClass = 'dot-warn';
    } else {
      statusLabel = 'Backend degraded';
      statusDotClass = 'dot-err';
    }
  }

  return (
    <>
      {mobileOpen && (
        <div className="sidebar-backdrop" onClick={onCloseMobile} aria-hidden="true" />
      )}
      <aside className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-icon">
              <Cpu size={18} />
            </div>
            <div>
              <div className="brand-name">CS RAG Assistant</div>
              <div className="brand-sub">ChromaDB · Ollama</div>
            </div>
          </div>
          <button
            type="button"
            className="icon-btn mobile-only"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
          >
            <X size={18} />
          </button>
        </div>

        <button
          type="button"
          className="new-chat-btn"
          onClick={() => {
            onNewChat();
            onSelectView('chat');
            onCloseMobile();
          }}
        >
          <Plus size={16} />
          <span>New Chat</span>
        </button>

        <nav className="sidebar-nav">
          <button
            type="button"
            className={`nav-item ${activeView === 'chat' ? 'active' : ''}`}
            onClick={() => {
              onSelectView('chat');
              onCloseMobile();
            }}
          >
            <MessageSquare size={16} />
            <span>Concept &amp; Code Chat</span>
          </button>
          <button
            type="button"
            className={`nav-item ${activeView === 'knowledge' ? 'active' : ''}`}
            onClick={() => {
              onSelectView('knowledge');
              onCloseMobile();
            }}
          >
            <Database size={16} />
            <span>Knowledge Base</span>
            <span className="nav-badge">{documentsCount}</span>
          </button>
        </nav>

        <div className="sidebar-controls">
          <label className="control-label" htmlFor="subject-filter">
            <Filter size={13} />
            <span>Subject Focus</span>
          </label>
          <select
            id="subject-filter"
            className="subject-select"
            value={selectedSubject}
            onChange={(e) => onSubjectChange(e.target.value)}
          >
            <option value="All Subjects">All Subjects</option>
            {CS_SUBJECTS.map((subj) => (
              <option key={subj} value={subj}>
                {subj}
              </option>
            ))}
          </select>

          <label className="control-label" htmlFor="chat-mode-switch">
            <Database size={13} />
            <span>Chat Mode</span>
          </label>
          <div id="chat-mode-switch" className="mode-segmented">
            <button
              type="button"
              className={`mode-btn ${chatMode === 'cs_expert' ? 'active' : ''}`}
              onClick={() => onChatModeChange('cs_expert')}
              title="Prioritize local ChromaDB notes, and also answer any CS question"
            >
              CS Expert + RAG
            </button>
            <button
              type="button"
              className={`mode-btn ${chatMode === 'rag_only' ? 'active' : ''}`}
              onClick={() => onChatModeChange('rag_only')}
              title="Answer strictly from uploaded local ChromaDB notes only"
            >
              RAG Only
            </button>
          </div>

          <label className="control-label" htmlFor="llm-provider-select">
            <Cpu size={13} />
            <span>LLM Provider</span>
          </label>
          <select
            id="llm-provider-select"
            className="subject-select"
            value={selectedProvider}
            onChange={(e) => onProviderChange(e.target.value)}
          >
            {(llmProviders.length > 0
              ? llmProviders
              : [
                  { id: 'mistral_local', label: 'Mistral Local', model: 'mistral-small:24b' },
                  { id: 'ollama', label: 'Ollama (Local)', model: 'llama3.2' },
                ]
            ).map((p) => (
              <option key={p.id} value={p.id}>
                {p.label} ({p.model})
              </option>
            ))}
          </select>

          <button
            type="button"
            className={`toggle-row ${beginnerMode ? 'enabled' : ''}`}
            onClick={onToggleBeginnerMode}
          >
            <div className="toggle-label">
              <GraduationCap size={15} />
              <span>Beginner-Friendly Mode</span>
            </div>
            <span className="toggle-switch">
              <span className="toggle-knob" />
            </span>
          </button>
        </div>

        <div className="sidebar-history">
          <div className="history-header">
            <span>Recent Chats</span>
            {conversations.length > 0 && (
              <button
                type="button"
                className="clear-link-btn"
                onClick={onClearAllHistory}
                title="Clear all conversations"
              >
                Clear all
              </button>
            )}
          </div>
          {conversations.length === 0 ? (
            <div className="history-empty">No saved conversations yet.</div>
          ) : (
            <div className="history-list">
              {conversations.map((conv) => (
                <div
                  key={conv.conversation_id}
                  className={`history-item ${
                    conv.conversation_id === activeConversationId && activeView === 'chat'
                      ? 'active'
                      : ''
                  }`}
                >
                  <button
                    type="button"
                    className="history-item-btn"
                    onClick={() => {
                      onSelectConversation(conv.conversation_id);
                      onSelectView('chat');
                      onCloseMobile();
                    }}
                  >
                    <MessageSquare size={13} className="history-icon" />
                    <div className="history-text">
                      <span className="history-title">{conv.title}</span>
                      <span className="history-meta">
                        {formatRelativeDate(conv.updated_at)}
                      </span>
                    </div>
                  </button>
                  <button
                    type="button"
                    className="history-del-btn"
                    onClick={() => onDeleteConversation(conv.conversation_id)}
                    title="Delete chat"
                    aria-label="Delete conversation"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="sidebar-footer">
          <div className="status-indicator">
            <span className={`status-dot ${statusDotClass}`} />
            <span>{statusLabel}</span>
          </div>
          {health?.llm?.model && (
            <div className="status-model">
              {health.llm.provider}: {health.llm.model}
            </div>
          )}
          {health?.embedding_model?.model && (
            <div className="status-model">
              embed: {health.embedding_model.model}{' '}
              {health.embedding_model.local_files_only ? '(local)' : ''}
            </div>
          )}
        </div>
      </aside>
    </>
  );
}
