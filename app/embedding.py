"""Embedding model factory (Ollama-backed, runs fully offline)."""
from langchain_ollama import OllamaEmbeddings

from . import config


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )
