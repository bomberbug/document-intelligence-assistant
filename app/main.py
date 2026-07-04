"""FastAPI application: document upload + grounded Q&A endpoints."""
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import config, generation, ingestion
from .embedding import get_embeddings
from .retrieval import RetrievalPipeline

app = FastAPI(title="Document Intelligence Assistant")

os.makedirs(config.UPLOAD_DIR, exist_ok=True)
pipeline = RetrievalPipeline(get_embeddings())


class QueryRequest(BaseModel):
    question: str


class SourcePassage(BaseModel):
    source: str
    page: int | None = None
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourcePassage]


def _sources_from(docs_scores) -> list[SourcePassage]:
    return [
        SourcePassage(
            source=str(doc.metadata.get("source", "unknown")),
            page=doc.metadata.get("page"),
            score=round(score, 4),
            excerpt=doc.page_content[:300],
        )
        for doc, score in docs_scores
    ]


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF/TXT/MD file and index it into the vector store."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".txt", ".md"}:
        raise HTTPException(400, "Only PDF, TXT, or MD files are supported.")
    dest = Path(config.UPLOAD_DIR) / file.filename
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        chunks = ingestion.ingest_file(str(dest))
        n = pipeline.add_documents(chunks)
    except Exception as exc:  # surface ingestion errors clearly
        raise HTTPException(500, f"Ingestion failed: {exc}") from exc
    return {"filename": file.filename, "chunks_indexed": n}


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    """Answer a question with source-grounded passages (non-streaming)."""
    docs_scores = pipeline.retrieve(req.question)
    if not docs_scores:
        raise HTTPException(404, "No documents indexed yet. Upload one first.")
    docs = [d for d, _ in docs_scores]
    return QueryResponse(
        answer=generation.answer(req.question, docs),
        sources=_sources_from(docs_scores),
    )


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    """Stream answer tokens as server-sent events."""
    docs_scores = pipeline.retrieve(req.question)
    if not docs_scores:
        raise HTTPException(404, "No documents indexed yet. Upload one first.")
    docs = [d for d, _ in docs_scores]

    def event_gen():
        for token in generation.answer_stream(req.question, docs):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/health")
async def health():
    return {"status": "ok", "indexed": pipeline.store is not None}
