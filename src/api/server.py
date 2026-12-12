from typing import Optional
from pathlib import Path
import os
import tempfile
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agents.teaching_agent import TeachingAgent
from src.vector_store import get_vector_store

app = FastAPI(
    title="SMIT Teaching Agent API",
    description="Advanced RAG-powered educational assistant for Sikkim Manipal Institute of Technology",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

dashboard_path = Path(__file__).resolve().parent.parent / "dashboard"
_agent: Optional[TeachingAgent] = None


def get_agent() -> TeachingAgent:
    global _agent
    if _agent is None:
        _agent = TeachingAgent()
    return _agent


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str = "default"
    no_cache: bool = False
    verify: bool = True


class AskResponse(BaseModel):
    answer: str
    sources: list
    confidence: float
    mode: str
    model: str
    verified: bool
    from_cache: bool = False
    retrieval_count: int = 0


class IngestResponse(BaseModel):
    files: int
    chunks: int
    documents: int


class HistoryResponse(BaseModel):
    turns: list


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    index = dashboard_path / "index.html"
    if index.exists():
        return HTMLResponse(index.read_text(encoding="utf-8", errors="ignore"))
    return HTMLResponse("<h1>SMIT Teaching Agent API</h1><p>Dashboard not found. Visit <a href='/docs'>/docs</a>.</p>")


@app.get("/health")
async def health():
    store = get_vector_store()
    try:
        agent = get_agent()
        llm_name = agent.pipeline.llm.name if hasattr(agent.pipeline, "llm") else "unknown"
    except Exception:
        llm_name = "degraded (agent failed to load)"
    return {
        "status": "healthy",
        "chunks_in_db": store.count(),
        "llm_provider": llm_name,
        "version": app.version,
    }


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    try:
        agent = get_agent()
        result = agent.ask(
            request.query,
            session_id=request.session_id,
            use_cache=not request.no_cache,
            verify=request.verify,
        )
        return AskResponse(
            answer=result.answer,
            sources=result.sources,
            confidence=result.confidence,
            mode=result.mode,
            model=result.model,
            verified=result.verified,
            from_cache=result.from_cache,
            retrieval_count=result.retrieval_count,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)):
    import tempfile
    import os

    suffix = os.path.splitext(file.filename or ".txt")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = get_agent().ingest(tmp_path)
        return IngestResponse(**result)
    finally:
        os.unlink(tmp_path)


@app.post("/ingest/directory")
async def ingest_directory(path: str = Query(..., description="Path to directory")):
    from pathlib import Path
    p = Path(path)
    if not p.exists() or not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {path}")
    try:
        result = get_agent().ingest(str(p))
        return IngestResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{session_id}", response_model=HistoryResponse)
async def get_history(session_id: str):
    turns = get_agent().get_history(session_id)
    return HistoryResponse(turns=turns)


@app.delete("/history/{session_id}")
async def clear_history(session_id: str):
    get_agent().clear_history(session_id)
    return {"status": "cleared"}


@app.get("/stats")
async def stats():
    try:
        agent = get_agent()
        return {"vector_db_type": "ChromaDB", **agent.stats()}
    except Exception:
        store = get_vector_store()
        return {"total_chunks": store.count(), "vector_db_type": "ChromaDB", "llm": "unavailable"}


# -----------------------------
# Compatibility API (/api/v1/*)
# -----------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096)
    conversation_id: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    top_k: int | None = None


@app.get("/api/v1/health")
async def health_v1():
    h = await health()
    return {"status": "ok" if h.get("status") == "healthy" else h.get("status", "ok"), **h}


@app.post("/api/v1/chat")
async def chat_v1(request: ChatRequest):
    conv_id = request.conversation_id or str(uuid.uuid4())
    result = get_agent().ask(request.message, session_id=conv_id)
    return {
        "answer": result.answer,
        "conversation_id": conv_id,
        "sources": [
            {
                "content": (s.get("content") or "")[:300],
                "document": s.get("source") or s.get("filename") or "Unknown",
                "score": round(float(s.get("score", 0.0)), 4),
                "chunk_index": int(s.get("chunk_index", 0) or 0),
            }
            for s in result.sources
        ],
        "grounded": bool(result.sources),
    }


@app.post("/api/v1/upload")
async def upload_v1(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or ".txt")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    try:
        result = get_agent().ingest(tmp_path)
        return {
            "status": "success",
            "message": f"Successfully ingested '{file.filename}'",
            "filename": file.filename,
            "document_id": str(uuid.uuid4()),
            "chunks_count": int(result.get("chunks", 0)),
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


@app.post("/api/v1/summary")
async def summary_v1(payload: dict):
    max_length = int(payload.get("max_length", 500))
    question = (
        f"Summarize the key points from the available SMIT learning materials in under {max_length} words. "
        "Use bullet points and be factual based on sources."
    )
    result = get_agent().ask(question, session_id=f"summary-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
    return {"summary": result.answer, "document_ids": payload.get("document_ids") or []}


@app.post("/api/v1/quiz")
async def quiz_v1(payload: dict):
    num_questions = int(payload.get("num_questions", 5))
    difficulty = str(payload.get("difficulty", "medium"))
    topic = payload.get("topic") or "the uploaded SMIT course materials"
    prompt = (
        f"Generate {num_questions} {difficulty} multiple-choice quiz questions about {topic}. "
        "Return ONLY valid JSON array where each item has: question, options (4 strings), correct_answer, explanation, difficulty."
    )
    result = get_agent().ask(prompt, session_id=f"quiz-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
    # best-effort parse; return raw-friendly structure
    import json, re
    raw = result.answer.strip()
    m = re.search(r"(\[.*\])", raw, re.DOTALL)
    questions = []
    if m:
        try:
            data = json.loads(m.group(1))
            for item in data[:num_questions]:
                if isinstance(item, dict):
                    questions.append({
                        "question": item.get("question", ""),
                        "options": item.get("options", []),
                        "correct_answer": item.get("correct_answer", ""),
                        "explanation": item.get("explanation", ""),
                        "difficulty": item.get("difficulty", difficulty),
                    })
        except Exception:
            questions = []
    return {"questions": questions, "document_ids": payload.get("document_ids") or [], "total_questions": len(questions)}


@app.get("/api/v1/recommendations")
async def recommendations_v1(question: str = Query(..., min_length=1), top_k: int = 4):
    prompt = f"Based on SMIT materials, give study recommendations for: {question}. Include next steps and topics to review."
    result = get_agent().ask(prompt, session_id=f"reco-{uuid.uuid4().hex[:8]}", use_cache=False, verify=False)
    return {"question": question, "recommendations": result.answer}


@app.get("/api/v1/history/{conversation_id}")
async def history_v1(conversation_id: str):
    turns = get_agent().get_history(conversation_id)
    messages = []
    for t in turns:
        messages.append({"role": "user", "content": t.get("query", "")})
        messages.append({"role": "assistant", "content": t.get("answer", "")})
    return {"conversation_id": conversation_id, "messages": messages}


@app.get("/api/v1/stats")
async def stats_v1():
    return await stats()
