# 🎓 SMIT AI Teaching Agent

An intelligent Retrieval-Augmented Generation (RAG) teaching assistant for **Saylani Mass IT Training (SMIT)**. This agent answers student questions based on uploaded course materials using a complete RAG pipeline with LangChain, ChromaDB, FastAPI, and Streamlit.

## Features

- **📄 Document Ingestion** — Upload PDF, DOCX, TXT, and Markdown files (API + CLI)
- **🔍 Hybrid Retrieval** — Dense embeddings + BM25 sparse search fused with RRF
- **🎯 Reranking** — Cross-encoder reranking for higher-precision context selection
- **🧠 Query Expansion** — Multi-query / HyDE-style expansion for better recall
- **🧭 Query Routing** — Auto-detects teaching / syllabus / assignment / general intent
- **✅ Grounding Checks** — Self-RAG style verification pass to reduce hallucinations
- **💬 Chat + Memory** — Session-based conversational context
- **📝 Quiz / Summary / Recommendations** — Learning workflows over ingested materials
- **📚 Source Citations** — Answers include retrieved source metadata/scores
- **⚡ Cache + Fallbacks** — Response cache with TTL and graceful local/mock fallbacks

## Architecture

```
                    ┌─────────────┐
                    │  Streamlit   │
                    │   Frontend   │
                    └──────┬──────┘
                           │ HTTP (/api/v1/* compat)
                    ┌──────▼──────────────────────┐
                    │  FastAPI (src.api.server)   │
                    │  + CLI (smit-teacher)       │
                    └──────┬──────────────────────┘
                           │
                 ┌─────────▼─────────┐
                 │  TeachingAgent    │
                 │ (routing+memory)  │
                 └─────────┬─────────┘
                           │
                 ┌─────────▼─────────┐
                 │   RAG Pipeline    │
                 │ expand→retrieve→  │
                 │ rerank→generate→  │
                 │ verify+cache      │
                 └───┬──────────┬────┘
                     │          │
          ┌──────────▼───┐  ┌──▼───────────┐
          │ Hybrid Search │  │ LLM Provider │
          │ Dense+BM25+RRF│  │ Ollama/Zen/  │
          └──────┬────────┘  │ OpenAI/Claude│
                 │           └──────────────┘
         ┌───────▼────────┐
         │ Chroma VectorDB│
         │ + local cache  │
         └────────────────┘
```

## Project Structure

```
.
├── src/                     # Canonical advanced RAG implementation
│   ├── agents/              # Query routing + teaching agent orchestration
│   ├── api/server.py        # FastAPI server (primary) + /api/v1 compatibility
│   ├── cli/main.py          # `smit-teacher` CLI
│   ├── embeddings/          # Embeddings + cache (local/sentence-transformers/mock)
│   ├── generation/          # LLM providers, prompts, memory
│   ├── ingestion/           # Loader/chunker/ingestion pipeline
│   ├── rag/                 # RAG pipeline + self-verification
│   ├── retrieval/           # Hybrid retriever, reranker, query expansion
│   └── vector_store/        # Chroma store abstraction
├── app/                     # Compatibility layer (routes/schemas wrap src agent)
├── frontend/streamlit_app.py# Streamlit UI (uses /api/v1 endpoints)
├── data/                    # Documents + cache + vector DB
├── tests/                   # Tests
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Prerequisites

- Python 3.11+
- OpenAI API key (or compatible LLM API endpoint)
- [uv](https://docs.astral.sh/uv/) (optional, for faster package management)

## Setup

### 1. Clone & Navigate

```bash
git clone <repo-url>
cd smit-teaching-agent
```

### 2. Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and set your LLM API key:

```env
LLM_API_KEY=sk-your-openai-api-key
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Backend

```bash
uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
```

This serves the advanced RAG pipeline (hybrid retrieval + reranking + query expansion + memory + self-verification) and also exposes compatibility endpoints under `/api/v1/*` for the Streamlit app.

API docs available at: http://localhost:8000/docs

### 5. Run the Frontend

In a separate terminal:

```bash
streamlit run frontend/streamlit_app.py --server.port 8501
```

Open http://localhost:8501 in your browser.

### Docker (Alternative)

```bash
docker compose up --build
```

This starts both the API (port 8000) and frontend (port 8501).

## API Endpoints

| Method | Endpoint               | Description                    |
|--------|------------------------|--------------------------------|
| GET    | `/api/v1/health`       | Health check                   |
| POST   | `/api/v1/upload`       | Upload learning documents      |
| POST   | `/api/v1/chat`         | Ask a question                 |
| POST   | `/api/v1/quiz`         | Generate quiz questions        |
| POST   | `/api/v1/summary`      | Summarize documents            |
| GET    | `/api/v1/recommendations` | Get learning recommendations |
| GET    | `/api/v1/history/{id}` | Get conversation history       |
| GET    | `/api/v1/stats`        | Vector store statistics        |

### Example: Upload a Document

```bash
curl -X POST http://localhost:8000/api/v1/upload \
  -F "file=@data/sample/smit_courses.md"
```

### Example: Ask a Question

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is Python?"}'
```

### Example: Generate a Quiz

```bash
curl -X POST http://localhost:8000/api/v1/quiz \
  -H "Content-Type: application/json" \
  -d '{"num_questions": 5, "difficulty": "easy"}'
```

## Running Tests

```bash
pytest tests/ -v
```

## Configuration

All configuration is via environment variables (see `.env.example`):

| Variable              | Default                | Description                       |
|-----------------------|------------------------|-----------------------------------|
| `LLM_API_KEY`         | —                      | OpenAI API key                    |
| `LLM_MODEL`           | `gpt-4o-mini`          | LLM model name                    |
| `LLM_TEMPERATURE`     | `0.3`                  | Response creativity (0-1)        |
| `EMBEDDING_MODEL`     | `text-embedding-3-small` | Embedding model                 |
| `CHUNK_SIZE`          | `1000`                 | Document chunk size (chars)       |
| `CHUNK_OVERLAP`       | `200`                  | Chunk overlap (chars)             |
| `RETRIEVAL_TOP_K`     | `4`                    | Number of chunks to retrieve      |
| `VECTOR_DB_TYPE`      | `chroma`               | Vector DB backend                 |
| `CHROMA_PERSIST_DIR`  | `vectordb`             | ChromaDB persistence directory    |

## Sample Data

A sample SMIT course material file is provided at `data/sample/smit_courses.md`. Upload it via the UI or API to start testing immediately.

## License

MIT
