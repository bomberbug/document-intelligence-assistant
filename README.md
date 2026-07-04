# Document Intelligence Assistant

A retrieval-augmented generation (RAG) service. Upload PDFs / text files,
which are chunked and embedded into a FAISS vector store; ask questions
and get source-grounded answers from a local LLM via Ollama — fully
offline, no API costs.

## Architecture

```
app/
  ingestion.py   load + chunk documents (RecursiveCharacterTextSplitter)
  embedding.py   Ollama embedding model factory
  retrieval.py   FAISS store + hybrid re-ranking (vector + lexical)
  generation.py  grounded prompting + token streaming
  main.py        FastAPI endpoints
tests/
  test_retrieval.py  pytest coverage over chunking + re-ranking logic
```

Pipeline: **upload → chunk → embed → FAISS** and
**question → semantic search (fetch k=12) → re-rank → top-4 → LLM → answer + sources**.

The re-ranker blends vector similarity (70%) with verbatim query-term
overlap (30%) to filter topically-similar-but-non-answering chunks,
reducing hallucination. The system prompt forces "answer only from
context / say I don't know."

## Prerequisites

1. Python 3.11+
2. [Ollama](https://ollama.com) installed and running, with models pulled:
   ```bash
   ollama pull llama3.1
   ollama pull nomic-embed-text
   ```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## Use

```bash
# index a document
curl -F "file=@mydoc.pdf" http://localhost:8000/documents

# ask (non-streaming, includes sources)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does section 3 say about payments?"}'

# ask (streaming tokens as SSE)
curl -N -X POST http://localhost:8000/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the introduction"}'
```

## Test

```bash
pytest -q
```

Tests cover chunk overlap, lexical scoring, re-rank ordering, and top-k
behavior — no Ollama or FAISS index required.
