import { useEffect, useRef } from 'react';
import {
  Send,
  Sparkles,
  Trash2,
  Upload,
  AlertCircle,
  Code2,
  BookOpen,
  Cpu,
  Database,
} from 'lucide-react';
import MessageBubble from './MessageBubble.jsx';

const STARTER_PROMPTS = [
  {
    icon: Code2,
    title: 'Binary Search & Complexity',
    text: 'Explain Binary Search step by step with a Python example, dry run, and time/space complexity.',
  },
  {
    icon: Database,
    title: 'ACID & Normalization',
    text: 'What are the ACID properties in DBMS and how does 3NF differ from BCNF?',
  },
  {
    icon: Cpu,
    title: 'Deadlocks in OS',
    text: 'Explain the four Coffman conditions for deadlock with a simple real-world analogy.',
  },
  {
    icon: BookOpen,
    title: 'Debug Python Code',
    text: 'Find the bug in this Python code and explain how to fix it:\n\ndef add_item(x, items=[]):\n    items.append(x)\n    return items',
  },
];

export default function ChatView({
  messages,
  input,
  onInputChange,
  onSend,
  isLoading,
  error,
  onDismissError,
  documentsCount,
  selectedSubject,
  chatMode,
  beginnerMode,
  onClearCurrentChat,
  onGoToKnowledgeBase,
  hasActiveConversation,
  health,
}) {
  const bottomRef = useRef(null);
  const textareaRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 180)}px`;
    }
  }, [input]);

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (input.trim() && !isLoading) {
        onSend();
      }
    }
  };

  const llmWarning =
    health?.llm && health.llm.status !== 'ok' && health.llm.status !== 'configured';

  return (
    <div className="chat-view">
      {llmWarning && (
        <div className="banner-warning">
          <AlertCircle size={15} />
          <span>
            {health.llm.status === 'model_missing'
              ? `Server is reachable (${health.llm.provider}), but model "${health.llm.model}" is missing. Run: ollama pull ${health.llm.model}`
              : health.llm.status === 'missing_api_key'
                ? 'OpenAI-compatible provider is selected, but OPENAI_API_KEY is not set in backend/.env.'
                : health.llm.provider === 'mistral_local'
                  ? `Mistral Local is unreachable at ${health.llm.base_url}. Check network access or switch LLM Provider to Ollama in the sidebar.`
                  : `Ollama is unreachable at ${health.llm.base_url}. Start Ollama ("ollama serve") or switch LLM Provider to Mistral Local in the sidebar.`}
          </span>
        </div>
      )}

      <div className="chat-scroll-area">
        {messages.length === 0 && !isLoading ? (
          <div className="empty-state">
            <div className="empty-hero-icon">
              <Sparkles size={26} />
            </div>
            <h1>Computer Science RAG Assistant</h1>
            <p className="empty-subtitle">
              Ask questions grounded in your uploaded PDF, DOCX, and TXT study notes.
              Get beginner-friendly definitions, code walkthroughs, complexity analysis, and verified page citations.
            </p>

            {documentsCount === 0 && (
              <button
                type="button"
                className="empty-upload-cta"
                onClick={onGoToKnowledgeBase}
              >
                <Upload size={15} />
                <span>Upload Study Materials to Get Started</span>
              </button>
            )}

            <div className="starter-grid">
              {STARTER_PROMPTS.map((item) => {
                const Icon = item.icon;
                return (
                  <button
                    key={item.title}
                    type="button"
                    className="starter-card"
                    onClick={() => onSend(item.text)}
                  >
                    <div className="starter-card-head">
                      <Icon size={15} />
                      <span>{item.title}</span>
                    </div>
                    <p>{item.text.replace(/\n+/g, ' ').slice(0, 95)}...</p>
                  </button>
                );
              })}
            </div>
          </div>
        ) : (
          <div className="messages-container">
            {messages.map((msg) => (
              <MessageBubble key={msg.message_id} message={msg} />
            ))}
            {isLoading && (
              <div className="message-row assistant-row">
                <div className="message-avatar avatar-bot">
                  <Sparkles size={16} />
                </div>
                <div className="message-content-wrapper">
                  <div className="message-header">
                    <span className="message-author">CS RAG Assistant</span>
                    <span className="message-model-badge">Searching ChromaDB &amp; generating...</span>
                  </div>
                  <div className="message-bubble bubble-assistant typing-bubble">
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                    <span className="typing-dot" />
                  </div>
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <div className="chat-composer-wrapper">
        {error && (
          <div className="error-toast">
            <AlertCircle size={15} />
            <span>{error}</span>
            <button type="button" onClick={onDismissError} className="error-close">
              Dismiss
            </button>
          </div>
        )}

        <div className="composer-box">
          <textarea
            ref={textareaRef}
            rows={1}
            className="composer-input"
            value={input}
            onChange={(e) => onInputChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              selectedSubject !== 'All Subjects'
                ? `Ask about ${selectedSubject}, or paste code to debug...`
                : 'Ask any CS question (DSA, DBMS, OS, Python, Java, C++...) or paste code...'
            }
            disabled={isLoading}
          />
          <div className="composer-actions">
            {hasActiveConversation && (
              <button
                type="button"
                className="icon-action-btn"
                onClick={onClearCurrentChat}
                title="Clear current chat"
                disabled={isLoading}
              >
                <Trash2 size={16} />
              </button>
            )}
            <button
              type="button"
              className="send-btn"
              onClick={() => onSend()}
              disabled={!input.trim() || isLoading}
              aria-label="Send message"
            >
              <Send size={16} />
            </button>
          </div>
        </div>
        <div className="composer-hint">
          <span>
            Mode: <strong>{chatMode === 'rag_only' ? 'RAG Only (Local Notes)' : 'CS Expert + RAG'}</strong> ·{' '}
            Filter: <strong>{selectedSubject}</strong> ·{' '}
            {beginnerMode ? 'Beginner Mode' : 'Concise'} ·{' '}
            {documentsCount} doc{documentsCount === 1 ? '' : 's'}
          </span>
          <span>Enter to send · Shift+Enter for newline</span>
        </div>
      </div>
    </div>
  );
}
