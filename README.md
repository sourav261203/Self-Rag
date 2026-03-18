# Self-RAG Document Intelligence

A production-ready **Self-RAG** pipeline with a Streamlit UI, combining:

- **self_rag_step7** — Full verify/revise loop (IsSUP → revise → IsUSE → rewrite-query)
- **self_rag_web** — Tavily web-search fallback when uploaded docs lack relevant info

---

## Architecture

```
START
 └─► decide_retrieval
       ├─► [no retrieval]  generate_direct ─────────────────────────────► END
       └─► [retrieval]     retrieve (FAISS vector store)
                             └─► is_relevant
                                   ├─► [relevant docs found]
                                   │     generate_from_context
                                   │       └─► is_sup
                                   │             ├─► [fully_supported / max retries]
                                   │             │     accept_answer
                                   │             │       └─► is_use
                                   │             │             ├─► [useful] ──────────────► END
                                   │             │             ├─► [not_useful, tries left]
                                   │             │             │     rewrite_question ──► retrieve (loop)
                                   │             │             └─► [not_useful, max tries]
                                   │             │                   no_answer_found ──────► END
                                   │             └─► [partially / no_support]
                                   │                   revise_answer ──► is_sup (loop)
                                   │
                                   └─► [no relevant docs]
                                         rewrite_web_query
                                           └─► web_search (Tavily)
                                                 └─► web_relevance_check
                                                       ├─► [relevant] generate_from_context …
                                                       └─► [none]     no_answer_found ────► END
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API keys

```bash
cp .env.example .env
# Edit .env and fill in OPENAI_API_KEY (and optionally TAVILY_API_KEY)
```

Or enter them directly in the sidebar when the app is running.

### 3. Run the app

```bash
streamlit run app.py
```

---

## Project Structure

```
self_rag_app/
├── app.py                    # Streamlit UI
├── requirements.txt
├── .env.example
└── rag/
    ├── __init__.py
    ├── state.py              # RAGState TypedDict
    ├── prompts.py            # All ChatPromptTemplate objects
    ├── nodes.py              # All LangGraph node functions
    ├── graph.py              # Graph construction + make_initial_state
    └── vectorstore.py        # PDF loading, chunking, FAISS, retriever
```

---

## Key Design Decisions

| Concern | Solution |
|---|---|
| Groundedness | IsSUP checks every generated answer; revision loop fixes hallucinations |
| Usefulness | IsUSE checks relevance to question; triggers VS query rewrite if not useful |
| Staleness / out-of-scope | Tavily web-search fallback when vector store yields no relevant chunks |
| Modularity | `build_nodes()` takes retriever + LLM at runtime — no module-level globals |
| UI | Streamlit with dark theme; debug panel shows IsSUP, IsUSE, sources, timings |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | ✅ | Used for embeddings (`text-embedding-3-large`) and `gpt-4o-mini` LLM |
| `TAVILY_API_KEY` | ☑ optional | Enables web-search fallback. Free tier available at tavily.com |
