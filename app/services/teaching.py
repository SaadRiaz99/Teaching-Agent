from __future__ import annotations

import json
import os
import tempfile
import uuid
from typing import Any

from app.models.schemas import (
    ChatResponse,
    QuizQuestion,
    QuizResponse,
    SourceCitation,
    SummaryResponse,
)
from app.utils.logger import logger

# Canonical advanced implementation lives in src/.
from src.agents.teaching_agent import TeachingAgent
from src.vector_store import get_vector_store


class TeachingService:
    """Compatibility wrapper over the advanced src TeachingAgent.

    This keeps the existing app/api + Streamlit contract working while routing
    all core RAG behavior (hybrid retrieval, rerank, memory, verification)
    through the more advanced src pipeline.
    """

    def __init__(self):
        self.agent = TeachingAgent()
        logger.info("TeachingService initialized (src.TeachingAgent backend)")

    def upload_document(self, file_content: bytes, filename: str) -> dict[str, Any]:
        suffix = os.path.splitext(filename or ".txt")[1] or ".txt"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_content)
            tmp_path = tmp.name
        try:
            result = self.agent.ingest(tmp_path)
            return {
                "status": "success",
                "message": f"Successfully ingested '{filename}'",
                "filename": filename,
                "document_id": str(uuid.uuid4()),
                "chunks_count": int(result.get("chunks", 0)),
            }
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def chat(
        self,
        message: str,
        conversation_id: str | None = None,
        temperature: float | None = None,  # kept for API compat
        max_tokens: int | None = None,    # kept for API compat
        top_k: int | None = None,          # kept for API compat
    ) -> ChatResponse:
        conv_id = conversation_id or str(uuid.uuid4())
        result = self.agent.ask(message, session_id=conv_id)
        sources = []
        for s in result.sources:
            meta_source = s.get("source") or s.get("filename") or "Unknown"
            sources.append(
                SourceCitation(
                    content=(s.get("content") or "")[:300],
                    document=str(meta_source),
                    score=round(float(s.get("score", 0.0)), 4),
                    chunk_index=int(s.get("chunk_index", 0) or 0),
                )
            )
        grounded = bool(result.sources) and "couldn't find relevant information" not in result.answer.lower()
        return ChatResponse(
            answer=result.answer,
            conversation_id=conv_id,
            sources=sources,
            grounded=grounded,
        )

    def generate_quiz(
        self,
        document_ids: list[str] | None = None,
        num_questions: int = 5,
        difficulty: str = "medium",
        topic: str | None = None,
    ) -> QuizResponse:
        topic_text = topic or "the uploaded SMIT course materials"
        prompt = (
            f"Generate {num_questions} {difficulty} multiple-choice quiz questions about {topic_text}. "
            "Return ONLY valid JSON array where each item has: "
            "question, options (4 strings), correct_answer, explanation, difficulty."
        )
        result = self.agent.ask(prompt, session_id=f"quiz-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
        questions = self._parse_quiz_response(result.answer, num_questions)
        docs_used = document_ids or self._all_sources()
        return QuizResponse(questions=questions, document_ids=docs_used, total_questions=len(questions))

    def generate_summary(
        self,
        document_ids: list[str] | None = None,
        max_length: int = 500,
    ) -> SummaryResponse:
        prompt = (
            f"Summarize the key points from the available SMIT learning materials in under {max_length} words. "
            "Use bullet points and be factual based on the sources."
        )
        result = self.agent.ask(prompt, session_id=f"summary-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
        return SummaryResponse(summary=result.answer, document_ids=document_ids or self._all_sources())

    def get_recommendations(self, question: str, top_k: int | None = None) -> str:
        prompt = (
            f"Based on the SMIT materials, suggest study recommendations for this request: {question}. "
            "Give practical next steps, topics to review, and suggested practice."
        )
        result = self.agent.ask(prompt, session_id=f"reco-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
        return result.answer

    def get_conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        turns = self.agent.get_history(conversation_id)
        messages: list[dict[str, str]] = []
        for t in turns:
            messages.append({"role": "user", "content": t.get("query", "")})
            messages.append({"role": "assistant", "content": t.get("answer", "")})
        return messages

    def get_stats(self) -> dict[str, Any]:
        stats = self.agent.stats()
        stats.setdefault("collection", "smit_docs")
        return stats

    def _all_sources(self) -> list[str]:
        try:
            chunks = get_vector_store().get_all_chunks()
            return sorted({str(c.metadata.get("source", "")) for c in chunks if c.metadata.get("source")})
        except Exception:
            return []

    def _parse_quiz_response(self, raw: str, expected: int) -> list[QuizQuestion]:
        try:
            raw = (raw or "").strip()
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.startswith("```"):
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
            # extract JSON array/object if wrapped in text
            if not raw.startswith("[") and not raw.startswith("{"):
                import re
                m = re.search(r"(\[.*\]|\{.*\})", raw, re.DOTALL)
                if m:
                    raw = m.group(1)
            data = json.loads(raw)
            if isinstance(data, dict):
                data = data.get("questions", data.get("quiz", [data]))
            questions: list[QuizQuestion] = []
            for item in data[:expected]:
                if not isinstance(item, dict):
                    continue
                options = item.get("options", [])
                if not isinstance(options, list):
                    options = [str(options)]
                questions.append(
                    QuizQuestion(
                        question=str(item.get("question", "")).strip(),
                        options=[str(o) for o in options][:4],
                        correct_answer=str(item.get("correct_answer", "")),
                        explanation=str(item.get("explanation", "")),
                        difficulty=str(item.get("difficulty", "medium")),
                    )
                )
            return [q for q in questions if q.question]
        except Exception as e:
            logger.error(f"Failed to parse quiz response: {e}")
            return []
