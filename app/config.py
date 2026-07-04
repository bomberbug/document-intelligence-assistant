"""Central configuration for the Document Intelligence Assistant."""
import os

# Ollama models (must be pulled locally: `ollama pull llama3.1` etc.)
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Chunking parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

# Retrieval parameters
FETCH_K = int(os.getenv("FETCH_K", "12"))   # candidates fetched from FAISS
TOP_K = int(os.getenv("TOP_K", "4"))        # candidates kept after re-ranking

# Storage
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "uploads")
VECTOR_DIR = os.getenv("VECTOR_DIR", "vector_store")
