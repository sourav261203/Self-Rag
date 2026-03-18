"""
State definition for the Self-RAG LangGraph pipeline.
Combines state from self_rag_step7 (full verify/revise loop)
and self_rag_web (web-search fallback).
"""

from typing import List, TypedDict, Literal
from langchain_core.documents import Document


class RAGState(TypedDict):
    # ── Core question ─────────────────────────────────────────────────────
    question: str

    # ── Retrieval routing ─────────────────────────────────────────────────
    need_retrieval: bool

    # Rewritten vector-store query (step7: rewrite_question loop)
    retrieval_query: str
    rewrite_tries: int          # how many times we've rewritten the VS query

    # ── Vector-store retrieval ────────────────────────────────────────────
    docs: List[Document]
    relevant_docs: List[Document]
    context: str

    # ── Web-search fallback ───────────────────────────────────────────────
    web_query: str              # optimised keyword query for Tavily
    used_web_search: bool       # flag so UI can show "web search was used"

    # ── Generation ────────────────────────────────────────────────────────
    answer: str

    # ── IsSUP (grounding check) + revise loop ────────────────────────────
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str]
    retries: int                # revise-answer retry counter

    # ── IsUSE (usefulness check) ──────────────────────────────────────────
    isuse: Literal["useful", "not_useful"]
    use_reason: str
