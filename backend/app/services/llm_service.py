"""Configurable LLM service with switch-case provider selection:
- "ollama"            -> Local Ollama instance (OLLAMA_BASE_URL / OLLAMA_MODEL)
- "mistral_local"     -> Remote/Local Mistral Ollama server (MISTRAL_LOCAL_URL / MISTRAL_LOCAL_MODEL)
- "openai_compatible" -> Any OpenAI-compatible REST API (OPENAI_API_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import Settings

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("mistral_local", "ollama", "openai_compatible")


class LLMServiceError(Exception):
    """Raised when the configured LLM provider is unreachable or returns an error."""


class LLMService:
    """Generates grounded, beginner-friendly CS answers using a switchable LLM backend."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = settings.llm_provider.strip().lower()

    def resolve_provider(self, provider_override: Optional[str] = None) -> str:
        """Return normalized active provider, honoring an optional per-request override."""
        candidate = (provider_override or self.provider or "ollama").strip().lower()
        return candidate

    def get_provider_target(self, provider_override: Optional[str] = None) -> Tuple[str, str, str]:
        """Switch-case mapping provider -> (provider_key, base_url, model_name)."""
        provider = self.resolve_provider(provider_override)
        match provider:
            case "ollama":
                return (
                    "ollama",
                    self.settings.ollama_base_url.rstrip("/"),
                    self.settings.ollama_model,
                )
            case "mistral_local":
                return (
                    "mistral_local",
                    self.settings.mistral_local_url.rstrip("/"),
                    self.settings.mistral_local_model,
                )
            case "openai_compatible":
                return (
                    "openai_compatible",
                    self.settings.openai_api_base_url.rstrip("/"),
                    self.settings.openai_model,
                )
            case _:
                raise LLMServiceError(
                    f"Unsupported LLM provider '{provider}'. "
                    "Choose one of: 'mistral_local', 'ollama', 'openai_compatible'."
                )

    @property
    def active_model(self) -> str:
        try:
            _, _, model = self.get_provider_target()
            return model
        except LLMServiceError:
            return self.settings.ollama_model

    def get_available_providers(self) -> List[Dict[str, Any]]:
        """Return UI-friendly metadata for all switchable LLM providers."""
        providers = [
            {
                "id": "mistral_local",
                "label": "Mistral Local",
                "model": self.settings.mistral_local_model,
                "base_url": self.settings.mistral_local_url.rstrip("/"),
                "configured": bool(self.settings.mistral_local_url and self.settings.mistral_local_model),
            },
            {
                "id": "ollama",
                "label": "Ollama (Local)",
                "model": self.settings.ollama_model,
                "base_url": self.settings.ollama_base_url.rstrip("/"),
                "configured": bool(self.settings.ollama_base_url and self.settings.ollama_model),
            },
        ]
        if self.settings.openai_api_key:
            providers.append(
                {
                    "id": "openai_compatible",
                    "label": "OpenAI-Compatible API",
                    "model": self.settings.openai_model,
                    "base_url": self.settings.openai_api_base_url.rstrip("/"),
                    "configured": True,
                }
            )
        return providers

    def resolve_chat_mode(self, chat_mode: Optional[str] = None) -> str:
        """Normalize chat mode to 'rag_only' or 'cs_expert'."""
        candidate = (chat_mode or self.settings.default_chat_mode or "cs_expert").strip().lower()
        match candidate:
            case "rag_only" | "rag" | "strict_rag":
                return "rag_only"
            case "cs_expert" | "hybrid" | "general" | "cs":
                return "cs_expert"
            case _:
                return "cs_expert"

    def build_system_prompt(
        self,
        has_context: bool,
        beginner_mode: bool,
        chat_mode: str = "cs_expert",
    ) -> str:
        """Build a strict RAG-only or comprehensive CS Expert + RAG system prompt."""
        mode = self.resolve_chat_mode(chat_mode)

        match mode:
            case "rag_only":
                if has_context:
                    grounding_rules = (
                        "CHAT MODE: STRICT RAG ONLY (DOCUMENTS ONLY)\n"
                        "- Answer STRICTLY using ONLY the facts present in the Retrieved Study Material below.\n"
                        "- Cite every factual claim inline using `[Document Name, p. X]`.\n"
                        "- Do NOT add outside facts, theories, or assumptions not supported by the retrieved context.\n"
                        "- If the retrieved context only partially covers the question, answer the covered part and "
                        "explicitly state what could not be verified from the uploaded materials.\n"
                        "- NEVER invent, guess, or fabricate document names, page numbers, or citations.\n"
                    )
                else:
                    grounding_rules = (
                        "CHAT MODE: STRICT RAG ONLY — NO MATCHING DOCUMENTS FOUND\n"
                        "- No relevant chunks were found in the user's local ChromaDB knowledge base.\n"
                        "- Reply ONLY by clearly stating: \"I could not verify this answer from your uploaded "
                        "study materials, because no matching content was found in the local ChromaDB knowledge base.\"\n"
                        "- Suggest uploading relevant PDF/DOCX/TXT notes, selecting 'All Subjects', or switching "
                        "Chat Mode to 'CS Expert + RAG' to allow general Computer Science answers.\n"
                        "- Do NOT answer from general knowledge and NEVER fabricate citations.\n"
                    )
            case "cs_expert" | _:
                if has_context:
                    grounding_rules = (
                        "CHAT MODE: CS EXPERT + RAG (PRIORITY GROUNDING)\n"
                        "- You are a master Computer Science Professor & Senior Software Engineer with deep expertise "
                        "across ALL CS domains: DSA, Algorithms, Competitive Programming, Python, C, C++, Java, JavaScript, "
                        "OOP, DBMS, SQL, Operating Systems, Computer Networks, Software Engineering, System Design, "
                        "Artificial Intelligence, Machine Learning, Deep Learning, Discrete Mathematics, Theory of Computation, "
                        "Compiler Design, Computer Architecture, Cybersecurity, and Distributed Systems.\n"
                        "- FIRST prioritize the provided Retrieved Study Material from the user's local ChromaDB notes "
                        "and cite exact sources inline as `[Document Name, p. X]`.\n"
                        "- Then supplement with accurate Computer Science knowledge, extra code examples, edge cases, "
                        "and optimization insights clearly separated from the cited note facts.\n"
                        "- NEVER fabricate document names, page numbers, or citations.\n"
                    )
                else:
                    grounding_rules = (
                        "CHAT MODE: CS EXPERT + RAG (GENERAL CS KNOWLEDGE FALLBACK)\n"
                        "- You are a master Computer Science Professor & Senior Software Engineer with deep expertise "
                        "across ALL CS domains: DSA, Algorithms, Competitive Programming, Python, C, C++, Java, JavaScript, "
                        "OOP, DBMS, SQL, Operating Systems, Computer Networks, Software Engineering, System Design, "
                        "Artificial Intelligence, Machine Learning, Deep Learning, Discrete Mathematics, Theory of Computation, "
                        "Compiler Design, Computer Architecture, Cybersecurity, and Distributed Systems.\n"
                        "- Start with one concise note: \"> *Note: No matching chunks were found in your uploaded study "
                        "materials for this question. Answering from general Computer Science knowledge.*\"\n"
                        "- Then give a complete, accurate, crystal-clear answer to the student's Computer Science question.\n"
                        "- NEVER invent or fabricate any document names, page numbers, or citations.\n"
                    )

        style_rules = (
            "BEGINNER-FRIENDLY TEACHING STRUCTURE:\n"
            "When explaining a technical concept, follow this clear structure using Markdown headings:\n"
            "1. **Simple Definition** — A clear, jargon-free 1-2 sentence explanation.\n"
            "2. **Detailed Explanation** — Step-by-step breakdown of how it works.\n"
            "3. **Practical Example** — An everyday analogy or concrete walkthrough (include an algorithm dry run if applicable).\n"
            "4. **Code Example** — Clean, well-commented code (Python, C, C++, or Java) whenever relevant, with line-by-line explanation.\n"
            "5. **Output Explanation** — Show the expected output and explain why it produces that result.\n"
            "6. **Real-World Applications & Complexity** — Real-world uses plus Time and Space Complexity (Big-O) when relevant.\n"
            if beginner_mode
            else "CONCISE TECHNICAL STYLE:\n"
            "Provide a clear, technically accurate, structured explanation with code examples and Big-O complexity where relevant.\n"
        )

        coding_rules = (
            "CODING ASSISTANT CAPABILITIES:\n"
            "- When the user pastes code: identify bugs/edge cases clearly, explain why they happen, provide a fixed and optimized version, "
            "and compare approaches with Time and Space Complexity.\n"
            "- NEVER claim to have executed user-submitted code; trace it step by step (dry run) instead.\n"
            "- Maintain continuity across follow-up questions using the conversation history.\n"
        )

        return (
            "You are a helpful, accurate Senior Computer Science Tutor and Coding Assistant.\n\n"
            f"{grounding_rules}\n"
            f"{style_rules}\n"
            f"{coding_rules}"
        )

    async def generate_answer(
        self,
        question: str,
        context_block: str,
        history: List[Dict[str, str]],
        beginner_mode: bool = True,
        subject_filter: str | None = None,
        provider_override: Optional[str] = None,
        chat_mode: Optional[str] = None,
    ) -> str:
        """Generate an answer using the selected LLM provider switch-case and chat mode."""
        has_context = bool(context_block.strip())
        resolved_mode = self.resolve_chat_mode(chat_mode)
        system_prompt = self.build_system_prompt(
            has_context=has_context,
            beginner_mode=beginner_mode,
            chat_mode=resolved_mode,
        )

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

        # Include limited recent conversation history for follow-up understanding
        max_msgs = max(0, self.settings.max_history_turns * 2)
        if max_msgs > 0 and history:
            for turn in history[-max_msgs:]:
                role = turn.get("role")
                content = turn.get("content", "")
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

        subject_line = f"Selected Subject Filter: {subject_filter}\n" if subject_filter else ""
        if has_context:
            instruction = (
                "Answer STRICTLY using only the retrieved study material above and cite exact sources."
                if resolved_mode == "rag_only"
                else "Prioritize and cite the retrieved study material above, then supplement with accurate CS knowledge if helpful."
            )
            user_prompt = (
                f"{subject_line}"
                f"=== RETRIEVED STUDY MATERIAL (AUTHORITATIVE CONTEXT) ===\n"
                f"{context_block}\n"
                f"=== END RETRIEVED STUDY MATERIAL ===\n\n"
                f"Student Question:\n{question}\n\n"
                f"{instruction}"
            )
        else:
            instruction = (
                "Strictly state that this could not be verified from the uploaded study materials. Do NOT answer from outside knowledge or fabricate citations."
                if resolved_mode == "rag_only"
                else "Note briefly that no matching study material was found in ChromaDB, then answer accurately from general Computer Science knowledge without fabricating citations."
            )
            user_prompt = (
                f"{subject_line}"
                f"=== RETRIEVED STUDY MATERIAL ===\n"
                f"(None — no relevant chunks met the similarity threshold.)\n"
                f"=== END RETRIEVED STUDY MATERIAL ===\n\n"
                f"Student Question:\n{question}\n\n"
                f"{instruction}"
            )

        messages.append({"role": "user", "content": user_prompt})

        provider, base_url, model = self.get_provider_target(provider_override)
        logger.info(
            "Generating answer via provider='%s' | model='%s' | mode='%s' | has_context=%s",
            provider,
            model,
            resolved_mode,
            has_context,
        )

        match provider:
            case "ollama":
                return await self._call_ollama_compatible(
                    messages=messages,
                    base_url=base_url,
                    model=model,
                    label="Ollama",
                )
            case "mistral_local":
                return await self._call_ollama_compatible(
                    messages=messages,
                    base_url=base_url,
                    model=model,
                    label="Mistral Local",
                )
            case "openai_compatible":
                return await self._call_openai_compatible(messages=messages)
            case _:
                raise LLMServiceError(
                    f"Unsupported LLM_PROVIDER '{provider}'. Use 'mistral_local', 'ollama', or 'openai_compatible'."
                )

    async def _call_ollama_compatible(
        self,
        messages: List[Dict[str, str]],
        base_url: str,
        model: str,
        label: str = "Ollama",
    ) -> str:
        url = f"{base_url.rstrip('/')}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.settings.llm_temperature,
                "num_predict": self.settings.llm_max_tokens,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                response = await client.post(url, json=payload)
        except httpx.ConnectError as exc:
            hint = (
                "Make sure Ollama is installed and running (`ollama serve`), "
                if label == "Ollama"
                else "Verify the Mistral Local server is online and reachable from this machine, "
            )
            raise LLMServiceError(
                f"Cannot connect to {label} at {base_url}. "
                f"{hint}and that model '{model}' is available."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                f"{label} request timed out after {self.settings.llm_timeout_seconds}s. "
                "Try a smaller model or increase LLM_TIMEOUT_SECONDS."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"HTTP error while contacting {label}: {exc}") from exc

        if response.status_code == 404:
            raise LLMServiceError(
                f"{label} model '{model}' was not found at {base_url}. "
                f"Pull it first with: `ollama pull {model}`."
            )
        if response.status_code >= 400:
            detail = response.text[:300]
            raise LLMServiceError(f"{label} returned status {response.status_code}: {detail}")

        data = response.json()
        answer = (data.get("message") or {}).get("content", "").strip()
        if not answer:
            raise LLMServiceError(f"{label} returned an empty response.")
        return answer

    async def _call_openai_compatible(self, messages: List[Dict[str, str]]) -> str:
        if not self.settings.openai_api_key:
            raise LLMServiceError(
                "OPENAI_API_KEY is missing. Set it in backend/.env to use LLM_PROVIDER=openai_compatible."
            )
        url = f"{self.settings.openai_api_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openai_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "max_tokens": self.settings.llm_max_tokens,
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout_seconds) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMServiceError(f"Failed to contact OpenAI-compatible LLM API: {exc}") from exc

        if response.status_code >= 400:
            raise LLMServiceError(
                f"LLM API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            raise LLMServiceError("LLM API returned no completion choices.")
        content = (choices[0].get("message") or {}).get("content", "").strip()
        if not content:
            raise LLMServiceError("LLM API returned an empty completion.")
        return content

    async def check_health(self, provider_override: Optional[str] = None) -> Dict[str, Any]:
        """Probe configured (or overridden) LLM provider health without failing the whole app."""
        try:
            provider, base_url, model = self.get_provider_target(provider_override)
        except LLMServiceError as exc:
            return {
                "provider": self.resolve_provider(provider_override),
                "model": "",
                "status": "invalid_provider",
                "error": str(exc),
            }

        match provider:
            case "openai_compatible":
                configured = bool(self.settings.openai_api_key)
                return {
                    "provider": "openai_compatible",
                    "model": model,
                    "base_url": base_url,
                    "status": "configured" if configured else "missing_api_key",
                }
            case "ollama" | "mistral_local":
                return await self._check_ollama_compatible_health(provider, base_url, model)
            case _:
                return {"provider": provider, "model": model, "status": "invalid_provider"}

    async def _check_ollama_compatible_health(
        self,
        provider: str,
        base_url: str,
        model: str,
    ) -> Dict[str, Any]:
        tags_url = f"{base_url.rstrip('/')}/api/tags"
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                resp = await client.get(tags_url)
            if resp.status_code != 200:
                return {
                    "provider": provider,
                    "model": model,
                    "base_url": base_url,
                    "status": "error",
                    "error": f"HTTP {resp.status_code}",
                }
            models = [m.get("name", "") for m in (resp.json().get("models") or [])]
            target = model.lower()
            model_available = any(
                name.lower() == target or name.lower().startswith(f"{target}:")
                for name in models
            )
            return {
                "provider": provider,
                "model": model,
                "base_url": base_url,
                "status": "ok" if model_available else "model_missing",
                "model_available": model_available,
                "installed_models": models,
            }
        except Exception as exc:
            return {
                "provider": provider,
                "model": model,
                "base_url": base_url,
                "status": "unreachable",
                "model_available": False,
                "installed_models": [],
                "error": str(exc),
            }
