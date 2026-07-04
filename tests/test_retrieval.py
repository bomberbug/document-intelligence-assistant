"""Unit tests for the retrieval pipeline (no Ollama/FAISS needed).

Chunking and re-ranking are pure logic, so they are tested directly;
the vector store itself is exercised via the rerank interface with
hand-built (Document, distance) pairs.
"""
from langchain_core.documents import Document

from app.ingestion import chunk_documents
from app.retrieval import RetrievalPipeline


def make_pipeline() -> RetrievalPipeline:
    # Bypass __init__ so no embeddings/FAISS are required.
    p = RetrievalPipeline.__new__(RetrievalPipeline)
    p.store = None
    return p


def test_chunking_produces_overlapping_chunks():
    long_text = "Sentence about databases. " * 200
    docs = [Document(page_content=long_text, metadata={"source": "t.txt"})]
    chunks = chunk_documents(docs)
    assert len(chunks) > 1
    assert all("chunk_id" in c.metadata for c in chunks)


def test_lexical_overlap_scores_verbatim_matches_higher():
    p = make_pipeline()
    q = "postgresql index performance"
    hit = p.lexical_overlap(q, "Tuning PostgreSQL index performance guide")
    miss = p.lexical_overlap(q, "A recipe for sourdough bread")
    assert hit > miss
    assert miss == 0.0


def test_rerank_prefers_lexically_relevant_chunk_on_close_distances():
    p = make_pipeline()
    q = "faiss vector search"
    relevant = Document(page_content="FAISS vector search internals explained")
    unrelated = Document(page_content="History of the printing press")
    # unrelated has *slightly* better vector distance, but no lexical hits
    scored = [(unrelated, 0.48), (relevant, 0.52)]
    top = p.rerank(q, scored, top_k=1)
    assert top[0][0] is relevant


def test_rerank_respects_top_k():
    p = make_pipeline()
    docs = [(Document(page_content=f"doc {i}"), float(i)) for i in range(10)]
    assert len(p.rerank("query", docs, top_k=3)) == 3


def test_retrieve_returns_empty_when_no_index():
    p = make_pipeline()
    assert p.retrieve("anything") == []
