# RAG Knowledge Assistant

> Enterprise-grade Retrieval-Augmented Generation (RAG) API built with **FastAPI**, **LangChain**, **FAISS**, and the **OpenAI API**.

## Architecture

```
Query → FAISS Semantic Search → Context-Augmented Prompt → OpenAI LLM → Grounded Answer
```

## Tech Stack

| Layer | Technology |
|---|---|
| API Framework | FastAPI + Uvicorn |
| RAG Orchestration | LangChain (LCEL) |
| Vector Store | FAISS (local, in-process) |
| Embeddings | OpenAI `text-embedding-3-small` |
| LLM | OpenAI `gpt-4o-mini` (configurable) |
| Config | Pydantic BaseSettings |
| Testing | Pytest |

## Project Structure

```
├── main.py                        # ASGI entrypoint
├── requirements.txt
├── .env.example                   # Config template
├── app/
│   ├── core/
│   │   ├── config.py              # Settings singleton
│   │   └── exceptions.py         # Domain exceptions
│   ├── models/schemas.py          # Pydantic v2 API schemas
│   ├── services/
│   │   ├── ingestion/             # Loader + Chunker pipeline
│   │   ├── retrieval/             # FAISS vector store
│   │   └── generation/            # LCEL LLM chain
│   └── api/
│       ├── server.py              # FastAPI app factory
│       └── routes/                # /query + /ingest endpoints
└── tests/                         # 27 passing tests
```

## Quick Start

### 1. Clone & Setup
```bash
git clone https://github.com/YOUR_USERNAME/rag-knowledge-assistant.git
cd rag-knowledge-assistant
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Run
```bash
uvicorn main:app --reload
# API docs: http://localhost:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ingest/directory` | Ingest all docs from `raw_docs/` folder |
| `POST` | `/ingest/upload` | Upload a single `.pdf`, `.md`, or `.txt` |
| `POST` | `/query` | Ask a question, get a sourced answer |
| `GET` | `/health` | System status + vector store state |

### Example Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"user_query": "What is the refund policy?", "k": 4, "score_threshold": 0.3}'
```

**Response:**
```json
{
  "answer": "Enterprise licenses are eligible for a full refund within 30 days of purchase.",
  "sources": [
    {
      "source": "sample_enterprise_docs.md",
      "chunk_index": 3,
      "relevance_score": 0.8721
    }
  ],
  "total_sources": 1
}
```

## Supported Document Types

| Format | Loader |
|---|---|
| `.pdf` | `PyPDFLoader` (pure Python, no native deps) |
| `.md` | `TextLoader` |
| `.txt` | `TextLoader` |

## Testing

```bash
pytest tests/ -v
# Expected: 27 passed
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | **required** | Your OpenAI API key |
| `LLM_MODEL_NAME` | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_MODEL_NAME` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between chunks |
| `VECTOR_STORE_PATH` | `app/data/vector_store` | FAISS index location |

## License

MIT
