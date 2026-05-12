"""Streamlit demo: McKesson-branded RAG chat over uploaded documents.

Run with:
    streamlit run streamlit_app.py

Required environment (see .env):
    MCK_CLIENT_ID, MCK_CLIENT_SECRET   - Okta credentials for MuleSoft auth
    LANGSMITH_API_KEY                  - to send traces to LangSmith
    LANGSMITH_TRACING=true             - enable tracing
    LANGSMITH_PROJECT=document-rag-poc - LangSmith project name (optional)
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from dotenv import load_dotenv

# Load env BEFORE importing anything that builds clients.
load_dotenv(Path(__file__).parent / ".env")

import streamlit as st

from agents.chat import analyze_with_agents, answer_question, index_document


# ---------------------------------------------------------------------------
# Page config + McKesson-style chrome
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="McKesson Document Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


_MCK_BLUE = "#007DBA"
_MCK_NAVY = "#002F6C"
_MCK_BG_SOFT = "#F4F6F9"


_CUSTOM_CSS = f"""
<style>
    /* Hide Streamlit default chrome */
    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}

    /* Header band */
    .mck-header {{
        background: linear-gradient(90deg, {_MCK_NAVY} 0%, {_MCK_BLUE} 100%);
        padding: 1.25rem 1.75rem;
        border-radius: 10px;
        color: white;
        margin-bottom: 1.5rem;
        display: flex;
        align-items: center;
        gap: 1rem;
        box-shadow: 0 4px 14px rgba(0, 47, 108, 0.18);
    }}
    .mck-logo {{
        background: white;
        color: {_MCK_NAVY};
        font-weight: 800;
        font-size: 1.4rem;
        letter-spacing: 0.3px;
        padding: 0.45rem 0.9rem;
        border-radius: 6px;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }}
    .mck-title {{
        font-size: 1.35rem;
        font-weight: 600;
        margin: 0;
    }}
    .mck-sub {{
        font-size: 0.9rem;
        opacity: 0.85;
        margin: 0;
    }}

    /* Chat bubbles */
    [data-testid="stChatMessage"] {{
        border-radius: 12px;
        padding: 0.25rem 0.5rem;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {_MCK_BLUE};
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
    }}
    .stButton > button:hover {{
        background-color: {_MCK_NAVY};
        color: white;
    }}

    /* Sidebar polish */
    section[data-testid="stSidebar"] {{
        background-color: {_MCK_BG_SOFT};
    }}
    section[data-testid="stSidebar"] h2 {{
        color: {_MCK_NAVY};
    }}

    /* Source pill */
    .src-pill {{
        display: inline-block;
        background: {_MCK_BG_SOFT};
        color: {_MCK_NAVY};
        border: 1px solid #d6dde6;
        border-radius: 999px;
        padding: 2px 10px;
        margin: 2px 4px 2px 0;
        font-size: 0.78rem;
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', monospace;
    }}
</style>
"""

st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# Header
st.markdown(
    f"""
    <div class="mck-header">
        <div class="mck-logo">McKESSON</div>
        <div>
            <p class="mck-title">Document Assistant</p>
            <p class="mck-sub">Upload a document and ask questions — answers are grounded in your file.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "indexed_paths" not in st.session_state:
    st.session_state.indexed_paths = []  # full absolute paths for the agent
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "mode" not in st.session_state:
    st.session_state.mode = "Multi-agent (orchestrator + fact-checker)"
if "summary_type" not in st.session_state:
    st.session_state.summary_type = "executive"


# ---------------------------------------------------------------------------
# Sidebar — upload + status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## Document")
    uploaded = st.file_uploader(
        "Upload a PDF, TXT, or Markdown file",
        type=["pdf", "txt", "md"],
        accept_multiple_files=False,
    )

    if uploaded is not None:
        # Persist upload to a stable temp path so the indexer can read it.
        upload_dir = Path(tempfile.gettempdir()) / "mck_docs"
        upload_dir.mkdir(parents=True, exist_ok=True)
        dest = upload_dir / uploaded.name

        if dest.name not in st.session_state.indexed_files:
            dest.write_bytes(uploaded.getbuffer())
            with st.spinner(f"Indexing **{uploaded.name}**..."):
                try:
                    result = index_document(str(dest))
                    if result["indexed"]:
                        st.success(
                            f"Indexed **{uploaded.name}** — {result['chunks']} chunks"
                        )
                    else:
                        st.info(f"**{uploaded.name}** already indexed — ready.")
                    st.session_state.indexed_files.append(dest.name)
                    st.session_state.indexed_paths.append(str(dest.resolve()))
                except Exception as e:
                    st.error(f"Failed to index: {e}")

    st.markdown("---")
    st.markdown("### Session")
    st.code(st.session_state.session_id, language=None)

    st.markdown("### Indexed files")
    if st.session_state.indexed_files:
        for f in st.session_state.indexed_files:
            st.markdown(f"- `{f}`")
    else:
        st.caption("No files indexed yet.")

    st.markdown("---")
    st.markdown("### Mode")
    st.session_state.mode = st.radio(
        "Pipeline",
        options=[
            "Multi-agent (orchestrator + fact-checker)",
            "Quick Q&A (single-shot RAG)",
        ],
        index=0 if st.session_state.mode.startswith("Multi") else 1,
        label_visibility="collapsed",
    )
    if st.session_state.mode.startswith("Multi"):
        st.session_state.summary_type = st.selectbox(
            "Summary style",
            options=["executive", "detailed", "bullet"],
            index=["executive", "detailed", "bullet"].index(
                st.session_state.summary_type
            ),
        )

    st.markdown("---")
    st.markdown("### Tracing")
    tracing_on = os.getenv("LANGSMITH_TRACING", "").lower() in {"true", "1", "yes"}
    project = os.getenv("LANGSMITH_PROJECT", "(default)")
    if tracing_on:
        st.success(f"LangSmith ON · project `{project}`")
    else:
        st.warning("LangSmith tracing disabled")

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🩺" if msg["role"] == "assistant" else None):
        st.markdown(msg["content"])
        if msg.get("sources"):
            pills = "".join(
                f'<span class="src-pill">{s["source"]} · p.{s["page"]}</span>'
                for s in msg["sources"]
            )
            st.markdown(pills, unsafe_allow_html=True)


prompt = st.chat_input("Ask a question about the uploaded document...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🩺"):
        try:
            if st.session_state.mode.startswith("Multi"):
                if not st.session_state.indexed_paths:
                    raise RuntimeError(
                        "Upload a document first — the orchestrator needs a file to analyze."
                    )
                # Use the most recently uploaded document for analysis.
                doc_path = st.session_state.indexed_paths[-1]
                with st.status(
                    "Running multi-agent pipeline...", expanded=True
                ) as status:
                    st.write("**1.** Orchestrator received the question")
                    st.write(
                        "**2.** Calling `analyze_document` (extract + summarize)"
                    )
                    st.write("**3.** Delegating to `fact-checker` subagent")
                    result = analyze_with_agents(
                        document_path=doc_path,
                        query=prompt,
                        summary_type=st.session_state.summary_type,
                        thread_id=st.session_state.session_id,
                    )
                    status.update(
                        label="Multi-agent pipeline complete", state="complete"
                    )
                st.markdown(result["answer"])
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": [],
                    }
                )
            else:
                with st.spinner("Thinking..."):
                    result = answer_question(prompt)
                st.markdown(result["answer"])
                if result["sources"]:
                    pills = "".join(
                        f'<span class="src-pill">{s["source"]} · p.{s["page"]}</span>'
                        for s in result["sources"]
                    )
                    st.markdown(pills, unsafe_allow_html=True)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result["sources"],
                    }
                )
        except Exception as e:
            err = f"Sorry — something went wrong: `{type(e).__name__}: {e}`"
            st.error(err)
            st.session_state.messages.append(
                {"role": "assistant", "content": err, "sources": []}
            )
