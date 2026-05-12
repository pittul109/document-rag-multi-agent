from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver

from agents.extractor import analyze_document
from agents.fact_checker import verify_claims
from agents.mck_auth import ANTHROPIC_BASE_URL, CLAUDE_MODEL, get_bearer_token


def _build_claude(max_tokens: int) -> ChatAnthropic:
    """Build a Claude client pointed at the MuleSoft Anthropic proxy with a
    fresh Bearer token. Used by both the orchestrator and the fact-checker
    subagent so that deepagents does not bypass the corporate gateway via
    init_chat_model.
    """
    token = get_bearer_token()
    return ChatAnthropic(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        base_url=ANTHROPIC_BASE_URL,
        api_key="unused-bearer-auth",
        default_headers={"Authorization": f"Bearer {token}"},
    )

SYSTEM_PROMPT = """You are a document analysis assistant. Follow this two-step workflow:

1. Call analyze_document with:
   - document_path: the file or directory path provided
   - query: a broad query covering what the user wants (e.g. "key findings, methodology, results, and conclusions")
   - summary_type: executive | detailed | bullet (match the user's request; default executive)

2. Delegate to the 'fact-checker' subagent with:
   - The document_path
   - The full summary text returned in step 1

Present both the summary and the fact-check report to the user.
Do not decompose into more tool calls than necessary.
"""

FACT_CHECKER_PROMPT = """You are a fact-checking specialist. You receive a summary and a document path.
Call verify_claims with the document_path and the full summary text.
Return the complete fact-check report.
"""


def create_orchestrator():
    fact_checker_subagent = {
        "name": "fact-checker",
        "description": "Verifies each claim in a summary against the original source document passages",
        "system_prompt": FACT_CHECKER_PROMPT,
        "model": _build_claude(max_tokens=3000),
        "tools": [verify_claims],
    }

    return create_deep_agent(
        name="document-rag-orchestrator",
        model=_build_claude(max_tokens=4000),
        system_prompt=SYSTEM_PROMPT,
        tools=[analyze_document],
        subagents=[fact_checker_subagent],
        backend=FilesystemBackend(root_dir=".", virtual_mode=False),
        checkpointer=MemorySaver(),
    )
