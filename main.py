import argparse
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from agents.orchestrator import create_orchestrator


def build_prompt(document_path: str, query: str, summary_type: str) -> str:
    return (
        f"Analyze the document(s) at '{document_path}'.\n\n"
        f"Extraction query: {query}\n\n"
        f"After extracting the relevant information, generate a {summary_type} summary."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-agent RAG: extract information from documents and generate summaries."
    )
    parser.add_argument("document_path", help="Path to a PDF, .txt file, or directory of documents")
    parser.add_argument(
        "--query",
        default="Extract all key information, findings, and important details",
        help="What to extract from the documents (default: extract all key information)",
    )
    parser.add_argument(
        "--summary-type",
        choices=["executive", "detailed", "bullet"],
        default="executive",
        help="Type of summary to generate (default: executive)",
    )
    parser.add_argument(
        "--thread-id",
        default=None,
        help="Session thread ID for conversation continuity (default: auto-generated)",
    )
    args = parser.parse_args()

    doc_path = Path(args.document_path)
    if not doc_path.exists():
        print(f"Error: '{args.document_path}' does not exist.")
        raise SystemExit(1)

    thread_id = args.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"Thread ID: {thread_id}")
    print(f"Document path: {args.document_path}")
    print(f"Query: {args.query}")
    print(f"Summary type: {args.summary_type}")
    print("-" * 60)

    agent = create_orchestrator()
    prompt = build_prompt(args.document_path, args.query, args.summary_type)

    result = agent.invoke(
        {"messages": [{"role": "user", "content": prompt}]},
        config=config,
    )

    messages = result.get("messages", [])
    if messages:
        print(messages[-1].content)
    else:
        print("No response received.")


if __name__ == "__main__":
    main()
