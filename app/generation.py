"""Answer generation: grounded prompting + streaming via a local LLM."""
from collections.abc import Iterator

from langchain_ollama import ChatOllama
from langchain_core.documents import Document

from . import config

SYSTEM_PROMPT = (
    "You are a document question-answering assistant. Answer ONLY from "
    "the provided context passages. If the context does not contain the "
    "answer, say you don't know - do not invent information. Keep answers "
    "concise and reference the source passages you used."
)


def build_prompt(query: str, docs: list[Document]) -> str:
    context_blocks = []
    for i, doc in enumerate(docs, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        context_blocks.append(
            f"[Passage {i} | source: {src} | page: {page}]\n{doc.page_content}"
        )
    context = "\n\n".join(context_blocks)
    return f"Context passages:\n\n{context}\n\nQuestion: {query}\n\nAnswer:"


def get_llm() -> ChatOllama:
    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.1,
    )


def answer(query: str, docs: list[Document]) -> str:
    llm = get_llm()
    messages = [("system", SYSTEM_PROMPT), ("user", build_prompt(query, docs))]
    return llm.invoke(messages).content


def answer_stream(query: str, docs: list[Document]) -> Iterator[str]:
    """Yield answer tokens as they are generated (for SSE streaming)."""
    llm = get_llm()
    messages = [("system", SYSTEM_PROMPT), ("user", build_prompt(query, docs))]
    for chunk in llm.stream(messages):
        if chunk.content:
            yield chunk.content
