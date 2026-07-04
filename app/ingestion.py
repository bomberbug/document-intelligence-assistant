"""Document ingestion: load PDFs / text files and split into chunks."""
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from . import config


def load_document(path: str) -> list[Document]:
    """Load a PDF or plain-text file into LangChain Documents."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(path)
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return loader.load()


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks for embedding.

    Overlap preserves context across chunk boundaries so answers
    aren't cut off mid-thought.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Tag each chunk with its position for citation display.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def ingest_file(path: str) -> list[Document]:
    """Full ingestion pipeline for one file: load -> chunk."""
    return chunk_documents(load_document(path))
