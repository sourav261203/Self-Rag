"""
Self-RAG Document Intelligence — Streamlit UI

Features:
  • Upload multiple PDF documents
  • Automatic chunking + FAISS embedding
  • Full Self-RAG pipeline (grounding + revision loop, usefulness loop)
  • Web-search fallback via Tavily when docs lack relevant info
  • Rich debug panel (sources, IsSUP, IsUSE, web-search badge)
"""

import os
import time

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

# ── Page config (must be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Self-RAG Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500;700&display=swap');

    :root {
        --bg:         #0d0f14;
        --surface:    #161920;
        --border:     #252830;
        --accent:     #6ee7b7;
        --accent2:    #38bdf8;
        --warn:       #fbbf24;
        --danger:     #f87171;
        --text:       #e2e8f0;
        --muted:      #64748b;
        --radius:     12px;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: var(--bg);
        color: var(--text);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: var(--surface);
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        font-family: 'DM Serif Display', serif;
        color: var(--accent);
    }

    /* Hero heading */
    .hero-title {
        font-family: 'DM Serif Display', serif;
        font-size: 2.6rem;
        font-style: italic;
        background: linear-gradient(120deg, #6ee7b7 0%, #38bdf8 60%, #a78bfa 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.1rem;
    }
    .hero-sub {
        font-family: 'DM Mono', monospace;
        font-size: 0.78rem;
        color: var(--muted);
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 1.8rem;
    }

    /* Upload zone */
    [data-testid="stFileUploader"] {
        background: var(--surface);
        border: 1px dashed var(--border);
        border-radius: var(--radius);
        padding: 0.5rem;
    }

    /* Chat bubbles */
    .bubble-user {
        background: linear-gradient(135deg, #1e293b 0%, #1a2234 100%);
        border: 1px solid var(--border);
        border-radius: var(--radius) var(--radius) 4px var(--radius);
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
    }
    .bubble-assistant {
        background: linear-gradient(135deg, #0f2027 0%, #0c1a22 100%);
        border: 1px solid #1e3a4a;
        border-left: 3px solid var(--accent);
        border-radius: 4px var(--radius) var(--radius) var(--radius);
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.5rem;
        font-size: 0.95rem;
        line-height: 1.65;
    }

    /* Metric chips */
    .chip {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        font-family: 'DM Mono', monospace;
        font-size: 0.72rem;
        font-weight: 500;
        margin-right: 0.35rem;
        margin-bottom: 0.25rem;
    }
    .chip-green  { background: #064e3b; color: #6ee7b7; border: 1px solid #065f46; }
    .chip-blue   { background: #0c2a3e; color: #38bdf8; border: 1px solid #0e3c5e; }
    .chip-yellow { background: #451a03; color: #fbbf24; border: 1px solid #78350f; }
    .chip-red    { background: #3f0e0e; color: #f87171; border: 1px solid #7f1d1d; }
    .chip-purple { background: #2e1065; color: #c4b5fd; border: 1px solid #4c1d95; }
    .chip-muted  { background: #1e2433; color: #94a3b8; border: 1px solid #2d3748; }

    /* Source card */
    .source-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 8px;
        padding: 0.6rem 0.9rem;
        margin-bottom: 0.4rem;
        font-size: 0.8rem;
        font-family: 'DM Mono', monospace;
        color: var(--muted);
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .source-card.web { border-left: 3px solid var(--accent2); }
    .source-card.pdf { border-left: 3px solid var(--accent); }

    /* Spinner override */
    .stSpinner > div { border-top-color: var(--accent) !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #064e3b, #065f46);
        color: var(--accent);
        border: 1px solid #065f46;
        border-radius: 8px;
        font-family: 'DM Mono', monospace;
        font-size: 0.82rem;
        letter-spacing: 0.05em;
        padding: 0.45rem 1.2rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #065f46, #047857);
        border-color: var(--accent);
        color: #fff;
    }

    /* Input */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stChatInputContainer textarea {
        background: var(--surface) !important;
        border-color: var(--border) !important;
        color: var(--text) !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
    }

    /* Divider */
    hr { border-color: var(--border); margin: 1rem 0; }

    /* Selectbox */
    .stSelectbox > div > div {
        background: var(--surface);
        border-color: var(--border);
        color: var(--text);
    }

    /* Progress bar */
    .stProgress > div > div > div { background-color: var(--accent); }

    /* Expander */
    .streamlit-expanderHeader {
        background: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        font-family: 'DM Mono', monospace;
        font-size: 0.8rem;
        color: var(--muted) !important;
    }

    /* Checkbox */
    .stCheckbox label { color: var(--muted); font-size: 0.85rem; }

    /* Scrollable chat area */
    .chat-area { max-height: 62vh; overflow-y: auto; padding-right: 0.4rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def issup_chip(issup: str) -> str:
    mapping = {
        "fully_supported":    ('<span class="chip chip-green">✓ fully supported</span>', "green"),
        "partially_supported":('<span class="chip chip-yellow">⚠ partially supported</span>', "yellow"),
        "no_support":         ('<span class="chip chip-red">✗ no support</span>', "red"),
    }
    return mapping.get(issup, ('<span class="chip chip-muted">–</span>', "muted"))[0]


def isuse_chip(isuse: str) -> str:
    return (
        '<span class="chip chip-green">✓ useful</span>'
        if isuse == "useful"
        else '<span class="chip chip-red">✗ not useful</span>'
    )


def render_sources(relevant_docs):
    if not relevant_docs:
        return
    for doc in relevant_docs:
        meta   = doc.metadata or {}
        source = meta.get("source", "unknown")
        is_web = source == "web"
        if is_web:
            title = meta.get("title", "Web result")
            url   = meta.get("url", "")
            st.markdown(
                f'<div class="source-card web">🌐 {title} — <a href="{url}" target="_blank" style="color:#38bdf8">{url[:60]}…</a></div>',
                unsafe_allow_html=True,
            )
        else:
            page = meta.get("page", "?")
            fname = os.path.basename(source)
            st.markdown(
                f'<div class="source-card pdf">📄 {fname} — page {page}</div>',
                unsafe_allow_html=True,
            )


# ── Session state defaults ─────────────────────────────────────────────────────

def init_session():
    defaults = {
        "retriever":    None,
        "app":          None,
        "chat_history": [],
        "doc_names":    [],
        "n_chunks":     0,
        "tavily_tool":  None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session()


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🧠 Self-RAG")
    st.markdown(
        '<p style="font-family:\'DM Mono\',monospace;font-size:0.7rem;color:#64748b;'
        'letter-spacing:0.1em;text-transform:uppercase;margin-top:-0.6rem;">'
        "Document Intelligence</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── API Keys ──────────────────────────────────────────────────────────
    st.markdown("### 🔑 API Keys")
    openai_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Your OpenAI key for embeddings + GPT-4o-mini.",
    )
    tavily_key = st.text_input(
        "Tavily API Key (optional)",
        value=os.getenv("TAVILY_API_KEY", ""),
        type="password",
        help="Leave blank to disable web-search fallback.",
    )

    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    st.divider()

    # ── Model settings ────────────────────────────────────────────────────
    st.markdown("### ⚙️ Model")
    model_name = st.selectbox(
        "LLM",
        ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
        index=0,
    )
    embed_model = st.selectbox(
        "Embedding model",
        ["text-embedding-3-large", "text-embedding-3-small"],
        index=0,
    )

    st.divider()

    # ── Document upload ───────────────────────────────────────────────────
    st.markdown("### 📂 Upload Documents")
    uploaded = st.file_uploader(
        "Drop PDF files here",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDFs to build the knowledge base.",
    )

    process_btn = st.button("⚡ Build Knowledge Base", use_container_width=True)

    if process_btn:
        if not openai_key:
            st.error("Please enter your OpenAI API key first.")
        elif not uploaded:
            st.warning("Upload at least one PDF first.")
        else:
            with st.spinner("Processing PDFs…"):
                from rag.vectorstore import process_uploaded_pdfs

                retriever, n_chunks, names = process_uploaded_pdfs(
                    uploaded,
                    embedding_model=embed_model,
                )
                st.session_state["retriever"] = retriever
                st.session_state["n_chunks"]  = n_chunks
                st.session_state["doc_names"] = names

            # Build Tavily tool if key provided
            if tavily_key:
                try:
                    from langchain_community.tools.tavily_search import TavilySearchResults
                    st.session_state["tavily_tool"] = TavilySearchResults(max_results=5)
                except Exception:
                    st.session_state["tavily_tool"] = None
            else:
                st.session_state["tavily_tool"] = None

            # Build LangGraph app
            llm = ChatOpenAI(model=model_name, temperature=0)
            from rag.graph import build_graph
            st.session_state["app"] = build_graph(
                retriever,
                llm,
                st.session_state["tavily_tool"],
            )

            st.success(f"✅ {n_chunks:,} chunks indexed from {len(names)} file(s).")
            st.session_state["chat_history"] = []   # reset chat on new docs

    # Status
    if st.session_state["retriever"]:
        st.divider()
        st.markdown("### 📊 Knowledge Base")
        for name in st.session_state["doc_names"]:
            st.markdown(
                f'<div class="source-card pdf">{name}</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<span class="chip chip-green">{st.session_state["n_chunks"]:,} chunks</span>'
            + (
                '<span class="chip chip-blue">🌐 Web search ON</span>'
                if st.session_state["tavily_tool"]
                else '<span class="chip chip-muted">Web search OFF</span>'
            ),
            unsafe_allow_html=True,
        )

    st.divider()
    show_debug = st.checkbox("Show debug panel", value=True)

    if st.session_state["chat_history"]:
        if st.button("🗑 Clear chat", use_container_width=True):
            st.session_state["chat_history"] = []
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────

st.markdown(
    '<h1 class="hero-title">Self-RAG Document Intelligence</h1>'
    '<p class="hero-sub">Grounded · Verified · Web-augmented</p>',
    unsafe_allow_html=True,
)

# ── Chat history ──────────────────────────────────────────────────────────────
chat_col, debug_col = st.columns([3, 2]) if show_debug else (st.container(), None)

with chat_col:
    with st.container():
        for turn in st.session_state["chat_history"]:
            st.markdown(
                f'<div class="bubble-user">👤 {turn["question"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="bubble-assistant">{turn["answer"]}</div>',
                unsafe_allow_html=True,
            )

    # ── Input bar ─────────────────────────────────────────────────────────
    question = st.chat_input(
        "Ask anything about your documents…",
        disabled=st.session_state["app"] is None,
    )

    if st.session_state["app"] is None:
        st.info(
            "👈 Upload your PDF documents and click **Build Knowledge Base** to get started.",
            icon="📂",
        )


# ── Query execution ───────────────────────────────────────────────────────────

if question and st.session_state["app"]:
    from rag.graph import make_initial_state

    app     = st.session_state["app"]
    state0  = make_initial_state(question)

    with chat_col:
        with st.spinner("Thinking…"):
            t0     = time.time()
            result = app.invoke(state0, config={"recursion_limit": 100})
            elapsed = time.time() - t0

    answer = result.get("answer", "No answer found.")

    # Store in history
    st.session_state["chat_history"].append(
        {
            "question":     question,
            "answer":       answer,
            "result":       result,
            "elapsed":      elapsed,
        }
    )

    # Immediately render the new turn in chat col
    with chat_col:
        st.markdown(
            f'<div class="bubble-user">👤 {question}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="bubble-assistant">{answer}</div>',
            unsafe_allow_html=True,
        )

    # Debug panel for latest turn
    if show_debug and debug_col:
        with debug_col:
            st.markdown("### 🔬 Debug Panel")

            # Timing & routing
            st.markdown(
                f'<span class="chip chip-muted">⏱ {elapsed:.2f}s</span>'
                + (
                    '<span class="chip chip-green">Retrieved</span>'
                    if result.get("need_retrieval")
                    else '<span class="chip chip-muted">Direct answer</span>'
                )
                + (
                    '<span class="chip chip-blue">🌐 Web search</span>'
                    if result.get("used_web_search")
                    else ""
                ),
                unsafe_allow_html=True,
            )

            # IsSUP
            issup = result.get("issup", "")
            if issup:
                st.markdown(
                    f"**Grounding (IsSUP):** {issup_chip(issup)}"
                    f'<span class="chip chip-muted">{result.get("retries", 0)} revision(s)</span>',
                    unsafe_allow_html=True,
                )
                evidence = result.get("evidence", [])
                if evidence:
                    with st.expander("Evidence quotes"):
                        for e in evidence:
                            st.markdown(f'> *"{e}"*')

            # IsUSE
            isuse = result.get("isuse", "")
            if isuse:
                st.markdown(
                    f"**Usefulness (IsUSE):** {isuse_chip(isuse)} "
                    f"— {result.get('use_reason', '')}",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<span class="chip chip-muted">'
                    f'{result.get("rewrite_tries", 0)} query rewrite(s)</span>',
                    unsafe_allow_html=True,
                )

            # Sources
            relevant_docs = result.get("relevant_docs", [])
            if relevant_docs:
                st.markdown(
                    f"**Sources** ({len(relevant_docs)} doc{'s' if len(relevant_docs) != 1 else ''}):"
                )
                render_sources(relevant_docs)

            # Retrieval query
            rq = result.get("retrieval_query", "")
            if rq:
                st.markdown(
                    f'<div class="source-card">🔍 VS query: <em>{rq}</em></div>',
                    unsafe_allow_html=True,
                )

            wq = result.get("web_query", "")
            if wq:
                st.markdown(
                    f'<div class="source-card web">🌐 Web query: <em>{wq}</em></div>',
                    unsafe_allow_html=True,
                )


# ── Historical debug panels (previous turns) ──────────────────────────────────
if show_debug and debug_col and len(st.session_state["chat_history"]) > 1:
    with debug_col:
        st.divider()
        st.markdown("#### Previous turns")
        for i, turn in enumerate(reversed(st.session_state["chat_history"][:-1]), 1):
            with st.expander(f"Turn -{i}: {turn['question'][:40]}…"):
                res = turn.get("result", {})
                issup = res.get("issup", "")
                if issup:
                    st.markdown(
                        f"**IsSUP:** {issup_chip(issup)} | "
                        f"**IsUSE:** {isuse_chip(res.get('isuse',''))}",
                        unsafe_allow_html=True,
                    )
                render_sources(res.get("relevant_docs", []))
                st.write(f"⏱ {turn.get('elapsed', 0):.2f}s")
