"""RAG + multi-agent helpers for the Streamlit demo.

Two modes are exposed, both wrapped in a LangSmith `@traceable`:

- `answer_question` — single-shot RAG (retrieve + Claude). Fast, one trace.
- `analyze_with_agents` — full multi-agent flow via the deepagents orchestrator
  (orchestrator -> analyze_document tool -> fact-checker subagent -> verify_claims).

`index_document` is shared by both modes.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import langsmith
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import traceable

from agents.extractor import (
    _MAX_CONTEXT_CHARS,
    _deduplicate,
    _get_model,
    _get_vectorstore,
    _load_raw_docs,
    _mark_indexed,
    _get_indexed_sources,
)
from agents.orchestrator import create_orchestrator


CHAT_SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about a document the user "
    "has uploaded. Use ONLY the provided source passages to answer. If the "
    "answer is not in the passages, say so plainly. Cite the source filename "
    "and page in square brackets when you use a fact, e.g. [report.pdf p.3]."
)


@traceable(name="index_document", run_type="chain")
def index_document(path: str) -> dict:
    """Load, chunk, and embed a document into the shared vector store.

    Idempotent: if the document was already indexed, this is a no-op and
    returns `{"indexed": False, ...}`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    cache_key = str(p.resolve())
    already = cache_key in _get_indexed_sources()
    if already:
        return {"indexed": False, "source": cache_key, "reason": "already indexed"}

    docs = _load_raw_docs(p)
    if not docs:
        raise ValueError(f"No readable content found at {path}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200
    ).split_documents(docs)

    # Bulk embedding payloads can exceed LangSmith's 20 MB multipart limit, so
    # disable tracing for the indexing call itself.
    with langsmith.tracing_context(enabled=False):
        try:
            _get_vectorstore().add_documents(chunks)
        except Exception as e:
            raise RuntimeError(f"Embedding/indexing failed: {type(e).__name__}: {e}") from e

    _mark_indexed(cache_key)
    return {
        "indexed": True,
        "source": cache_key,
        "chunks": len(chunks),
        "raw_docs": len(docs),
    }


@traceable(name="answer_question", run_type="chain")
def answer_question(question: str, k: int = 6) -> dict:
    """Retrieve relevant chunks and ask Claude to answer the user's question."""
    vs = _get_vectorstore()
    if vs._collection.count() == 0:
        return {
            "answer": "Please upload a document first — no content has been indexed yet.",
            "sources": [],
        }

    with langsmith.tracing_context(enabled=False):
        raw = vs.similarity_search(question, k=k)
    chunks = _deduplicate(raw, threshold=0.85)

    sources = []
    context_parts = []
    for doc in chunks:
        src = Path(doc.metadata.get("source", "")).name or "unknown"
        page = doc.metadata.get("page", "?")
        sources.append({"source": src, "page": page})
        context_parts.append(f"[{src} p.{page}]\n{doc.page_content}")
    context = "\n\n---\n\n".join(context_parts)

    if len(context) > _MAX_CONTEXT_CHARS:
        context = context[:_MAX_CONTEXT_CHARS] + "\n\n[...truncated]"

    resp = _get_model().invoke(
        [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Question: {question}\n\nSource passages:\n{context}",
            },
        ]
    )

    return {"answer": resp.content, "sources": sources}


@traceable(name="analyze_with_agents", run_type="chain")
def analyze_with_agents(
    document_path: str,
    query: str,
    summary_type: str = "executive",
    thread_id: str | None = None,
) -> dict:
    """Run the full multi-agent flow on a document.

    The deepagents orchestrator (Claude) calls `analyze_document` to produce a
    summary, then delegates to the `fact-checker` subagent (Claude) which calls
    `verify_claims`. The combined response is returned to the caller.

    Each call is one top-level LangSmith trace with the orchestrator + tool +
    subagent steps as nested children.
    """
    if summary_type not in {"executive", "detailed", "bullet"}:
        summary_type = "executive"

    prompt = (
        f"Analyze the document(s) at '{document_path}'.\n\n"
        f"Extraction query: {query}\n\n"
        f"After extracting the relevant information, generate a {summary_type} summary."
    )

    agent = create_orchestrator()
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}

    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config=config,
    )

    messages = result.get("messages", [])
    answer = messages[-1].content if messages else "(no response)"
    return {"answer": answer, "thread_id": config["configurable"]["thread_id"]}
