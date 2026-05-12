from pathlib import Path

import langsmith
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_openai import AzureOpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agents.mck_auth import (
    ANTHROPIC_BASE_URL,
    AZURE_API_VERSION,
    AZURE_BASE_URL,
    CHAT_DEPLOYMENT,
    CLAUDE_MODEL,
    EMBEDDING_DEPLOYMENT,
    get_bearer_token,
)

# Truncate context sent to the LLM so trace payloads stay under LangSmith's 20MB limit.
# At ~4 chars/token this is ~4k tokens of context, enough for a thorough summary.
_MAX_CONTEXT_CHARS = 16_000

CHROMA_DIR = "./chroma_db"
_INDEXED_SOURCES_FILE = Path(CHROMA_DIR) / "indexed_sources.txt"

_embeddings: AzureOpenAIEmbeddings | None = None
_vectorstore: Chroma | None = None
_indexed_sources: set[str] | None = None  # loaded lazily from disk

SUMMARY_PROMPTS = {
    "executive": (
        "Write a concise executive summary in 3-5 sentences covering the most important "
        "findings, conclusions, and implications. Be direct and use plain language."
    ),
    "detailed": (
        "Write a detailed structured summary with sections:\n"
        "## Background\n## Key Findings\n## Details\n## Conclusions\n\n"
        "Use clear prose. Preserve important facts, numbers, and names."
    ),
    "bullet": (
        "Extract all key facts, findings, and takeaways as a bullet-point list. "
        "Each bullet is one self-contained statement. "
        "Group related bullets under short bold headings where helpful."
    ),
}


def _get_embeddings() -> AzureOpenAIEmbeddings:
    """Azure OpenAI embeddings via the MuleSoft proxy, authed with a Bearer token
    from Okta. The token provider is invoked by the SDK on each request and uses
    the cached token until near expiry.
    """
    global _embeddings
    if _embeddings is None:
        _embeddings = AzureOpenAIEmbeddings(
            azure_endpoint=AZURE_BASE_URL,
            azure_deployment=EMBEDDING_DEPLOYMENT,
            api_version=AZURE_API_VERSION,
            azure_ad_token_provider=get_bearer_token,
            default_headers={"User-Agent": "mck-rag-streamlit/1.0"},
        )
    return _embeddings


def _get_vectorstore() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=_get_embeddings(),
            collection_name="documents",
        )
    return _vectorstore


def _get_model() -> ChatAnthropic:
    """Claude via the MuleSoft Anthropic proxy with Bearer auth.

    A fresh `ChatAnthropic` is built per call so the current (cached) bearer
    token is injected via `default_headers`. The `api_key` value is unused by
    the gateway but required by the SDK constructor.
    """
    token = get_bearer_token()
    return ChatAnthropic(
        model=CLAUDE_MODEL,
        max_tokens=2048,
        base_url=ANTHROPIC_BASE_URL,
        api_key="unused-bearer-auth",
        default_headers={"Authorization": f"Bearer {token}"},
    )


def _get_indexed_sources() -> set[str]:
    global _indexed_sources
    if _indexed_sources is None:
        if _INDEXED_SOURCES_FILE.exists():
            _indexed_sources = set(_INDEXED_SOURCES_FILE.read_text().splitlines())
        else:
            _indexed_sources = set()
    return _indexed_sources


def _mark_indexed(source: str) -> None:
    sources = _get_indexed_sources()
    if source not in sources:
        sources.add(source)
        _INDEXED_SOURCES_FILE.parent.mkdir(exist_ok=True)
        with open(_INDEXED_SOURCES_FILE, "a") as f:
            f.write(source + "\n")


def _load_raw_docs(path: Path) -> list[Document]:
    docs: list[Document] = []
    if path.is_dir():
        for loader_cls, glob in [(PyPDFLoader, "**/*.pdf"), (TextLoader, "**/*.txt")]:
            loader = DirectoryLoader(str(path), glob=glob, loader_cls=loader_cls, silent_errors=True)
            docs.extend(loader.load())
    elif path.suffix.lower() == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif path.suffix.lower() in {".txt", ".md"}:
        docs = TextLoader(str(path)).load()
    return docs


def _deduplicate(docs: list[Document], threshold: float = 0.82) -> list[Document]:
    kept: list[Document] = []
    kept_sets: list[set[str]] = []
    for doc in docs:
        words = set(doc.page_content.lower().split())
        union_sizes = [len(words | ws) for ws in kept_sets]
        if not any(
            len(words & ws) / max(u, 1) > threshold
            for ws, u in zip(kept_sets, union_sizes)
        ):
            kept.append(doc)
            kept_sets.append(words)
    return kept


@tool
def analyze_document(document_path: str, query: str, summary_type: str = "executive") -> str:
    """Load and index a document (cached), retrieve relevant chunks with deduplication,
    and generate a summary in a single LLM call.
    summary_type: executive | detailed | bullet
    """
    p = Path(document_path.strip())
    if not p.exists():
        return f"Error: path '{document_path}' does not exist."

    cache_key = str(p.resolve())
    if cache_key not in _get_indexed_sources():
        docs = _load_raw_docs(p)
        if not docs:
            return f"No readable documents found at '{document_path}'."
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
        # Disable tracing for bulk indexing — embedding hundreds of chunks produces
        # payloads that exceed LangSmith's 20 MB multipart limit.
        with langsmith.tracing_context(enabled=False):
            _get_vectorstore().add_documents(chunks)
        _mark_indexed(cache_key)

    vs = _get_vectorstore()
    with langsmith.tracing_context(enabled=False):
        raw = vs.similarity_search(query, k=8)
        raw += vs.similarity_search("main findings, methodology, and conclusions", k=6)
    chunks = _deduplicate(raw, threshold=0.82)

    context = "\n\n---\n\n".join(
        f"[{doc.metadata.get('source', '')} p.{doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in chunks
    )
    if len(context) > _MAX_CONTEXT_CHARS:
        context = context[:_MAX_CONTEXT_CHARS] + "\n\n[...truncated for trace size]"

    prompt = SUMMARY_PROMPTS.get(summary_type, SUMMARY_PROMPTS["executive"])
    return _get_model().invoke([
        {"role": "user", "content": f"{prompt}\n\nDocument content:\n{context}"},
    ]).content
