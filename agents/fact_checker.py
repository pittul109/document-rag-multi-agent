import langsmith
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic

from agents.extractor import _MAX_CONTEXT_CHARS, _deduplicate, _get_vectorstore

_model: ChatAnthropic | None = None

VERIFY_PROMPT = """You are a fact-checking assistant. Your job is to verify whether each claim
in the summary is supported by the provided source passages.

For each distinct claim in the summary:
1. Find the most relevant source passage(s)
2. Rate it as one of:
   - ✅ Supported — clearly backed by the source
   - ⚠️ Partially Supported — related content exists but the claim overstates or generalises
   - ❌ Not Found — no supporting evidence in the retrieved passages

Format your response as:

## Fact-Check Report

**Claim:** <claim text>
**Verdict:** <✅ / ⚠️ / ❌>
**Evidence:** <quote or explanation>

---

Repeat for every claim. End with a one-line overall confidence rating:
**Overall confidence:** High / Medium / Low
"""


def _get_model() -> ChatAnthropic:
    global _model
    if _model is None:
        _model = ChatAnthropic(model="claude-haiku-4-5-20251001", max_tokens=3000)
    return _model


@tool
def verify_claims(document_path: str, summary: str) -> str:
    """Re-retrieve source chunks from the indexed document and verify each claim in the summary.
    Returns a structured fact-check report with per-claim verdicts and an overall confidence rating.
    """
    vs = _get_vectorstore()
    if vs._collection.count() == 0:
        return "Error: no documents indexed. Run analyze_document first."

    with langsmith.tracing_context(enabled=False):
        raw = vs.similarity_search(summary[:500], k=8)
        raw += vs.similarity_search("main findings, methodology, and conclusions", k=6)
    chunks = _deduplicate(raw, threshold=0.82)

    context = "\n\n---\n\n".join(
        f"[{doc.metadata.get('source', '')} p.{doc.metadata.get('page', '?')}]\n{doc.page_content}"
        for doc in chunks
    )
    if len(context) > _MAX_CONTEXT_CHARS:
        context = context[:_MAX_CONTEXT_CHARS] + "\n\n[...truncated for trace size]"

    return _get_model().invoke([
        {
            "role": "user",
            "content": (
                f"{VERIFY_PROMPT}\n\n"
                f"## Summary to verify\n{summary}\n\n"
                f"## Source passages\n{context}"
            ),
        }
    ]).content
