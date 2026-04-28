from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langgraph.checkpoint.memory import MemorySaver

from agents.extractor import analyze_document
from agents.fact_checker import verify_claims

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
        "model": "claude-haiku-4-5-20251001",
        "tools": [verify_claims],
    }

    return create_deep_agent(
        name="document-rag-orchestrator",
        model="claude-sonnet-4-6",
        system_prompt=SYSTEM_PROMPT,
        tools=[analyze_document],
        subagents=[fact_checker_subagent],
        backend=FilesystemBackend(root_dir=".", virtual_mode=False),
        checkpointer=MemorySaver(),
    )
