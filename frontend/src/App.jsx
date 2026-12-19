import { useCallback, useEffect, useState } from 'react';
import { Menu, Database, MessageSquare } from 'lucide-react';
import Sidebar from './components/Sidebar.jsx';
import ChatView from './components/ChatView.jsx';
import KnowledgeBaseView from './components/KnowledgeBaseView.jsx';
import {
  clearChatHistory,
  deleteConversation,
  deleteDocument,
  fetchConversation,
  fetchConversations,
  fetchDocuments,
  fetchHealth,
  fetchLLMProviders,
  sendChatMessage,
} from './services/api.js';

export default function App() {
  const [activeView, setActiveView] = useState('chat');
  const [mobileOpen, setMobileOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [docsLoading, setDocsLoading] = useState(true);

  const [conversations, setConversations] = useState([]);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [messages, setMessages] = useState([]);

  const [selectedSubject, setSelectedSubject] = useState('All Subjects');
  const [llmProviders, setLlmProviders] = useState([]);
  const [selectedProvider, setSelectedProvider] = useState(() => {
    try {
      return localStorage.getItem('cs_rag_llm_provider') || '';
    } catch {
      return '';
    }
  });
  const [chatMode, setChatMode] = useState(() => {
    try {
      return localStorage.getItem('cs_rag_chat_mode') || 'cs_expert';
    } catch {
      return 'cs_expert';
    }
  });
  const [beginnerMode, setBeginnerMode] = useState(true);

  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [chatError, setChatError] = useState('');

  const refreshHealth = useCallback(async (providerOverride) => {
    const active = providerOverride !== undefined ? providerOverride : selectedProvider;
    try {
      const data = await fetchHealth(active);
      setHealth(data);
    } catch {
      setHealth(null);
    }
  }, [selectedProvider]);

  const refreshProviders = useCallback(async () => {
    try {
      const data = await fetchLLMProviders();
      const list = data?.providers || [];
      setLlmProviders(list);
      setSelectedProvider((prev) => {
        if (prev && list.some((p) => p.id === prev)) return prev;
        return data?.default_provider || 'mistral_local';
      });
    } catch {
      // Keep fallback options in Sidebar
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    try {
      const data = await fetchDocuments();
      setDocuments(data.documents || []);
      setTotalChunks(data.total_chunks || 0);
    } catch {
      // Handled gracefully by status dot
    } finally {
      setDocsLoading(false);
    }
  }, []);

  const refreshConversations = useCallback(async () => {
    try {
      const data = await fetchConversations();
      setConversations(Array.isArray(data) ? data : []);
    } catch {
      // Keep UI usable
    }
  }, []);

  useEffect(() => {
    refreshProviders();
    refreshDocuments();
    refreshConversations();
  }, [refreshProviders, refreshDocuments, refreshConversations]);

  useEffect(() => {
    refreshHealth(selectedProvider);
    const interval = setInterval(() => refreshHealth(selectedProvider), 30000);
    return () => clearInterval(interval);
  }, [refreshHealth, selectedProvider]);

  const handleProviderChange = (providerId) => {
    setSelectedProvider(providerId);
    try {
      localStorage.setItem('cs_rag_llm_provider', providerId);
    } catch {
      // Ignore storage failures
    }
    refreshHealth(providerId);
  };

  const handleChatModeChange = (mode) => {
    setChatMode(mode);
    try {
      localStorage.setItem('cs_rag_chat_mode', mode);
    } catch {
      // Ignore storage failures
    }
  };

  const handleNewChat = () => {
    setActiveConversationId(null);
    setMessages([]);
    setInput('');
    setChatError('');
  };

  const handleSelectConversation = async (conversationId) => {
    setChatError('');
    try {
      const detail = await fetchConversation(conversationId);
      setActiveConversationId(detail.conversation_id);
      setMessages(detail.messages || []);
    } catch (err) {
      setChatError(err.message || 'Could not load conversation.');
    }
  };

  const handleDeleteConversation = async (conversationId) => {
    try {
      await deleteConversation(conversationId);
      if (conversationId === activeConversationId) {
        handleNewChat();
      }
      await refreshConversations();
    } catch (err) {
      setChatError(err.message || 'Could not delete conversation.');
    }
  };

  const handleClearCurrentChat = async () => {
    if (!activeConversationId) {
      handleNewChat();
      return;
    }
    if (!window.confirm('Clear this conversation history?')) return;
    try {
      await clearChatHistory(activeConversationId);
      handleNewChat();
      await refreshConversations();
    } catch (err) {
      setChatError(err.message || 'Could not clear chat history.');
    }
  };

  const handleClearAllHistory = async () => {
    if (!window.confirm('Delete ALL conversation history? Your uploaded documents will remain safe.')) {
      return;
    }
    try {
      await clearChatHistory();
      handleNewChat();
      await refreshConversations();
    } catch (err) {
      setChatError(err.message || 'Could not clear history.');
    }
  };

  const handleDeleteDocument = async (documentId) => {
    await deleteDocument(documentId);
    await Promise.all([refreshDocuments(), refreshHealth()]);
  };

  const handleDocumentsChanged = async () => {
    await Promise.all([refreshDocuments(), refreshHealth()]);
  };

  const handleSend = async (presetText = null) => {
    const text = (presetText !== null ? presetText : input).trim();
    if (!text || isSending) return;

    setChatError('');
    if (presetText === null) setInput('');
    setIsSending(true);

    const optimisticUser = {
      message_id: `temp-${Date.now()}`,
      role: 'user',
      content: text,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const response = await sendChatMessage({
        message: text,
        conversationId: activeConversationId,
        subject: selectedSubject,
        beginnerMode,
        llmProvider: selectedProvider || null,
        chatMode,
      });

      setActiveConversationId(response.conversation_id);
      const assistantMessage = {
        message_id: response.message_id,
        role: 'assistant',
        content: response.answer,
        sources: response.sources || [],
        has_context: response.has_context,
        model: response.model,
        created_at: response.created_at,
      };
      setMessages((prev) => [...prev, assistantMessage]);
      await refreshConversations();
    } catch (err) {
      // Remove optimistic message so user can retry cleanly
      setMessages((prev) => prev.filter((m) => m.message_id !== optimisticUser.message_id));
      setInput(text);
      setChatError(err.message || 'Failed to generate a response.');
    } finally {
      setIsSending(false);
    }
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeView={activeView}
        onSelectView={setActiveView}
        conversations={conversations}
        activeConversationId={activeConversationId}
        onNewChat={handleNewChat}
        onSelectConversation={handleSelectConversation}
        onDeleteConversation={handleDeleteConversation}
        onClearAllHistory={handleClearAllHistory}
        selectedSubject={selectedSubject}
        onSubjectChange={setSelectedSubject}
        llmProviders={llmProviders}
        selectedProvider={selectedProvider || 'mistral_local'}
        onProviderChange={handleProviderChange}
        chatMode={chatMode}
        onChatModeChange={handleChatModeChange}
        beginnerMode={beginnerMode}
        onToggleBeginnerMode={() => setBeginnerMode((prev) => !prev)}
        documentsCount={documents.length}
        health={health}
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
      />

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setMobileOpen(true)}
              aria-label="Open menu"
            >
              <Menu size={19} />
            </button>
            <div className="topbar-title">
              {activeView === 'chat' ? (
                <>
                  <MessageSquare size={16} />
                  <span>Computer Science Coding &amp; Concept Assistant</span>
                </>
              ) : (
                <>
                  <Database size={16} />
                  <span>Knowledge Base</span>
                </>
              )}
            </div>
          </div>

          <div className="topbar-right">
            <button
              type="button"
              className="topbar-pill-btn"
              onClick={() =>
                setActiveView((prev) => (prev === 'chat' ? 'knowledge' : 'chat'))
              }
            >
              {activeView === 'chat' ? (
                <>
                  <Database size={14} />
                  <span>Manage Notes ({documents.length})</span>
                </>
              ) : (
                <>
                  <MessageSquare size={14} />
                  <span>Back to Chat</span>
                </>
              )}
            </button>
          </div>
        </header>

        {activeView === 'chat' ? (
          <ChatView
            messages={messages}
            input={input}
            onInputChange={setInput}
            onSend={handleSend}
            isLoading={isSending}
            error={chatError}
            onDismissError={() => setChatError('')}
            documentsCount={documents.length}
            selectedSubject={selectedSubject}
            chatMode={chatMode}
            beginnerMode={beginnerMode}
            onClearCurrentChat={handleClearCurrentChat}
            onGoToKnowledgeBase={() => setActiveView('knowledge')}
            hasActiveConversation={messages.length > 0}
            health={health}
          />
        ) : (
          <KnowledgeBaseView
            documents={documents}
            totalChunks={totalChunks}
            onDocumentsChanged={handleDocumentsChanged}
            onDeleteDocument={handleDeleteDocument}
            isLoading={docsLoading}
          />
        )}
      </main>
    </div>
  );
}
