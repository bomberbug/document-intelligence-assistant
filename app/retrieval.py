"""Vector store management and retrieval with lightweight re-ranking."""
import os

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from . import config


class RetrievalPipeline:
    """Owns the FAISS index and implements fetch -> re-rank -> top-k.

    Re-ranking strategy: FAISS returns FETCH_K candidates by embedding
    similarity; we then re-score them with a simple lexical-overlap
    boost (query terms appearing verbatim in the chunk) and keep TOP_K.
    This hybrid step catches cases where pure semantic similarity
    surfaces topically-related but non-answering chunks.
    """

    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.store: FAISS | None = None
        if os.path.isdir(config.VECTOR_DIR):
            self.store = FAISS.load_local(
                config.VECTOR_DIR,
                embeddings,
                allow_dangerous_deserialization=True,
            )

    # ---------- indexing ----------

    def add_documents(self, chunks: list[Document]) -> int:
        if self.store is None:
            self.store = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.store.add_documents(chunks)
        self.store.save_local(config.VECTOR_DIR)
        return len(chunks)

    # ---------- retrieval ----------

    @staticmethod
    def lexical_overlap(query: str, text: str) -> float:
        """Fraction of query terms that appear verbatim in the chunk."""
        q_terms = {t for t in query.lower().split() if len(t) > 2}
        if not q_terms:
            return 0.0
        text_lower = text.lower()
        hits = sum(1 for t in q_terms if t in text_lower)
        return hits / len(q_terms)

    def rerank(
        self, query: str, scored: list[tuple[Document, float]], top_k: int
    ) -> list[tuple[Document, float]]:
        """Combine vector similarity with lexical overlap and keep top_k.

        FAISS returns L2 distance (lower is better); convert to a
        similarity-ish score, then blend 70/30 with lexical overlap.
        """
        reranked = []
        for doc, distance in scored:
            vec_score = 1.0 / (1.0 + distance)
            lex_score = self.lexical_overlap(query, doc.page_content)
            final = 0.7 * vec_score + 0.3 * lex_score
            reranked.append((doc, final))
        reranked.sort(key=lambda pair: pair[1], reverse=True)
        return reranked[:top_k]

    def retrieve(self, query: str) -> list[tuple[Document, float]]:
        if self.store is None:
            return []
        candidates = self.store.similarity_search_with_score(
            query, k=config.FETCH_K
        )
        return self.rerank(query, candidates, config.TOP_K)
