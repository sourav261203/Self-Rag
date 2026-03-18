"""
Builds and returns the compiled Self-RAG LangGraph app.

Graph combines:
  • Full Self-RAG loop from self_rag_step7
    (decide → retrieve → relevance → generate → IsSUP+revise loop → IsUSE+rewrite loop)
  • Web-search fallback from self_rag_web
    (no relevant VS docs → rewrite web query → Tavily → relevance → generate or no-answer)
"""

from langgraph.graph import StateGraph, START, END

from .state import RAGState
from .nodes import build_nodes


def build_graph(retriever, llm, tavily_tool=None):
    """
    Parameters
    ----------
    retriever   : LangChain retriever
    llm         : ChatOpenAI instance
    tavily_tool : TavilySearchResults | None  – None disables web search

    Returns
    -------
    Compiled LangGraph app (call with app.invoke({...}))
    """
    nodes = build_nodes(retriever, llm, tavily_tool)

    g = StateGraph(RAGState)

    # ── Register nodes ────────────────────────────────────────────────────
    g.add_node("decide_retrieval",      nodes["decide_retrieval"])
    g.add_node("generate_direct",       nodes["generate_direct"])
    g.add_node("retrieve",              nodes["retrieve"])
    g.add_node("is_relevant",           nodes["is_relevant"])
    g.add_node("generate_from_context", nodes["generate_from_context"])
    g.add_node("no_answer_found",       nodes["no_answer_found"])
    g.add_node("is_sup",                nodes["is_sup"])
    g.add_node("accept_answer",         nodes["accept_answer"])
    g.add_node("revise_answer",         nodes["revise_answer"])
    g.add_node("is_use",                nodes["is_use"])
    g.add_node("rewrite_question",      nodes["rewrite_question"])
    g.add_node("rewrite_web_query",     nodes["rewrite_web_query"])
    g.add_node("web_search",            nodes["web_search"])

    # ── Edges ─────────────────────────────────────────────────────────────

    # Entry
    g.add_edge(START, "decide_retrieval")

    # Decide → direct or retrieve
    g.add_conditional_edges(
        "decide_retrieval",
        nodes["route_after_decide"],
        {"generate_direct": "generate_direct", "retrieve": "retrieve"},
    )

    # Direct generation → END
    g.add_edge("generate_direct", END)

    # Vector-store retrieval → relevance filter
    g.add_edge("retrieve", "is_relevant")

    # ── First relevance gate ───────────────────────────────────────────────
    # relevant → generate; none → web-search fallback
    g.add_conditional_edges(
        "is_relevant",
        nodes["route_after_relevance"],
        {
            "generate_from_context": "generate_from_context",
            "rewrite_web_query":     "rewrite_web_query",
        },
    )

    # ── Web-search fallback path ──────────────────────────────────────────
    g.add_edge("rewrite_web_query", "web_search")

    # After web search: re-run relevance filter
    # We reuse is_relevant but with a *second* conditional that has no further
    # fallback – we either generate or give up.
    # LangGraph requires unique node names, so we add a thin "is_relevant_web"
    # wrapper that calls the same logic but routes differently.

    # Actually LangGraph supports routing from the same node to different
    # destinations via different conditional edges registered on the same source.
    # Because we need different routing after web_search vs after retrieve, we
    # add a separate "web_relevance_check" node that is just is_relevant aliased.

    g.add_node(
        "web_relevance_check",
        nodes["is_relevant"],   # same function, different node name
    )
    g.add_edge("web_search", "web_relevance_check")

    g.add_conditional_edges(
        "web_relevance_check",
        nodes["route_after_relevance_web"],
        {
            "generate_from_context": "generate_from_context",
            "no_answer_found":       "no_answer_found",
        },
    )

    # ── Generation → IsSUP verify + revise loop ───────────────────────────
    g.add_edge("generate_from_context", "is_sup")

    g.add_conditional_edges(
        "is_sup",
        nodes["route_after_issup"],
        {
            "accept_answer": "accept_answer",
            "revise_answer": "revise_answer",
        },
    )

    # Revise loops back to is_sup
    g.add_edge("revise_answer", "is_sup")

    # accept_answer → IsUSE
    g.add_edge("accept_answer", "is_use")

    # ── IsUSE routing ─────────────────────────────────────────────────────
    g.add_conditional_edges(
        "is_use",
        nodes["route_after_isuse"],
        {
            "END":              END,
            "rewrite_question": "rewrite_question",
            "no_answer_found":  "no_answer_found",
        },
    )

    # Rewrite → retrieve (VS query rewrite loop)
    g.add_edge("rewrite_question", "retrieve")

    # No-answer terminal
    g.add_edge("no_answer_found", END)

    return g.compile()


def make_initial_state(question: str) -> RAGState:
    """Return a clean initial state for a new question."""
    return RAGState(
        question=question,
        need_retrieval=False,
        retrieval_query="",
        rewrite_tries=0,
        docs=[],
        relevant_docs=[],
        context="",
        web_query="",
        used_web_search=False,
        answer="",
        issup="no_support",
        evidence=[],
        retries=0,
        isuse="not_useful",
        use_reason="",
    )
