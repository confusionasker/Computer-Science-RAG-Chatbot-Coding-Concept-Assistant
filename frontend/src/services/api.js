const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request(path, options = {}) {
  const url = `${API_BASE}${path}`;
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error(
      'Unable to reach the backend server. Ensure FastAPI is running on http://127.0.0.1:8000.'
    );
  }

  let data = null;
  const contentType = response.headers.get('content-type') || '';
  if (contentType.includes('application/json')) {
    data = await response.json();
  } else {
    const text = await response.text();
    data = text ? { detail: text } : null;
  }

  if (!response.ok) {
    const detail = data?.detail || `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

export function fetchHealth(provider = '') {
  const query = provider ? `?provider=${encodeURIComponent(provider)}` : '';
  return request(`/api/health${query}`);
}

export function fetchLLMProviders() {
  return request('/api/llm/providers');
}

export function fetchSubjects() {
  return request('/api/subjects');
}

export function fetchDocuments(subject = '') {
  const query =
    subject && subject !== 'All Subjects'
      ? `?subject=${encodeURIComponent(subject)}`
      : '';
  return request(`/api/documents${query}`);
}

export function uploadDocuments(files, subject) {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }
  formData.append('subject', subject);
  return request('/api/upload', {
    method: 'POST',
    body: formData,
  });
}

export function deleteDocument(documentId) {
  return request(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: 'DELETE',
  });
}

export function sendChatMessage({
  message,
  conversationId,
  subject,
  beginnerMode,
  llmProvider,
  chatMode,
}) {
  return request('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      message,
      conversation_id: conversationId || null,
      subject: subject && subject !== 'All Subjects' ? subject : null,
      beginner_mode: beginnerMode,
      llm_provider: llmProvider || null,
      chat_mode: chatMode || 'cs_expert',
    }),
  });
}

export function fetchConversations() {
  return request('/api/conversations');
}

export function fetchConversation(conversationId) {
  return request(`/api/conversations/${encodeURIComponent(conversationId)}`);
}

export function deleteConversation(conversationId) {
  return request(`/api/conversations/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}

export function clearChatHistory(conversationId = null) {
  const query = conversationId
    ? `?conversation_id=${encodeURIComponent(conversationId)}`
    : '';
  return request(`/api/chat/history${query}`, {
    method: 'DELETE',
  });
}

export const CS_SUBJECTS = [
  'Data Structures and Algorithms',
  'Python Programming',
  'C and C++ Programming',
  'Java Programming',
  'Object-Oriented Programming',
  'Database Management Systems',
  'Operating Systems',
  'Computer Networks',
  'Software Engineering',
  'Artificial Intelligence and Machine Learning',
  'General Computer Science',
];

export function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatRelativeDate(isoString) {
  if (!isoString) return '';
  const date = new Date(isoString);
  const now = new Date();
  const diffSec = Math.floor((now - date) / 1000);
  if (diffSec < 60) return 'Just now';
  if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
  if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
  return date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}
