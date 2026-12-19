import { Bot, User, Check, Copy } from 'lucide-react';
import { useState } from 'react';
import MarkdownContent from './MarkdownContent.jsx';
import SourceReferences from './SourceReferences.jsx';

export default function MessageBubble({ message }) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === 'user';

  const handleCopyMessage = async () => {
    try {
      await navigator.clipboard.writeText(message.content || '');
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard failures
    }
  };

  return (
    <div className={`message-row ${isUser ? 'user-row' : 'assistant-row'}`}>
      <div className={`message-avatar ${isUser ? 'avatar-user' : 'avatar-bot'}`}>
        {isUser ? <User size={16} /> : <Bot size={16} />}
      </div>
      <div className="message-content-wrapper">
        <div className="message-header">
          <span className="message-author">
            {isUser ? 'You' : 'CS RAG Assistant'}
          </span>
          {!isUser && message.model && (
            <span className="message-model-badge">{message.model}</span>
          )}
          {!isUser && (
            <button
              type="button"
              className="msg-action-btn"
              onClick={handleCopyMessage}
              title="Copy answer"
            >
              {copied ? <Check size={13} /> : <Copy size={13} />}
            </button>
          )}
        </div>
        <div className={`message-bubble ${isUser ? 'bubble-user' : 'bubble-assistant'}`}>
          {isUser ? (
            <p className="user-message-text">{message.content}</p>
          ) : (
            <MarkdownContent content={message.content} />
          )}
        </div>
        {!isUser && (
          <SourceReferences
            sources={message.sources}
            hasContext={message.has_context}
          />
        )}
      </div>
    </div>
  );
}
