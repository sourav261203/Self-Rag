"""
LangGraph node functions for the Self-RAG pipeline.

Pipeline flow:
 START
   └─► decide_retrieval
         ├─► [no retrieval] generate_direct ──► END
         └─► [retrieval]    retrieve
                              └─► is_relevant
                                    ├─► [relevant docs] generate_from_context
                                    │                     └─► is_sup
                                    │                           ├─► [fully_supported / max retries] is_use
                                    │                           │       ├─► [useful]      END
                                    │                           │       ├─► [not_useful, tries left] rewrite_question ──► retrieve
                                    │                           │       └─► [not_useful, max tries]  no_answer_found  ──► END
                                    │                           └─► [partially / no_support] revise_answer ──► is_sup  (loop)
                                    └─► [no relevant docs] rewrite_web_query
                                                             └─► web_search
                                                                   └─► is_relevant  (loop back once)
                                                                         ├─► [relevant] generate_from_context ...
                                                                         └─► [still none] no_answer_found ──► END
"""

from typing import List, Literal

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from .prompts import (
    DECIDE_RETRIEVAL_PROMPT,
    DIRECT_GENERATION_PROMPT,
    IS_RELEVANT_PROMPT,
    RAG_GENERATION_PROMPT,
    IS_SUP_PROMPT,
    REVISE_PROMPT,
    IS_USE_PROMPT,
    REWRITE_FOR_RETRIEVAL_PROMPT,
    REWRITE_FOR_WEB_PROMPT,
)
from .state import RAGState

# ── Pydantic schemas for structured outputs ───────────────────────────────────

class RetrieveDecision(BaseModel):
    should_retrieve: bool = Field(
        ...,
        description="True if external documents are needed to answer reliably, else False.",
    )


class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True ONLY if the document contains info that can directly answer the question.",
    )


class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]
    evidence: List[str] = Field(default_factory=list)


class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]
    reason: str = Field(..., description="Short reason in 1 line.")


class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ...,
        description="Rewritten query optimized for vector retrieval against internal PDFs.",
    )


class WebQuery(BaseModel):
    query: str


# ─────────────────────────────────────────────────────────────────────────────
# Node factory: builds all nodes bound to the caller-supplied retriever + LLM.
# This avoids module-level globals so the app can swap models at runtime.
# ─────────────────────────────────────────────────────────────────────────────

def build_nodes(retriever, llm: ChatOpenAI, tavily_tool=None):
    """
    Return a dict of {node_name: callable} bound to *retriever* and *llm*.

    Parameters
    ----------
    retriever   : LangChain retriever (e.g., FAISS.as_retriever(...))
    llm         : ChatOpenAI instance
    tavily_tool : TavilySearchResults instance (optional; web search disabled if None)
    """

    # Structured-output variants
    _should_retrieve_llm = llm.with_structured_output(RetrieveDecision)
    _relevance_llm       = llm.with_structured_output(RelevanceDecision)
    _issup_llm           = llm.with_structured_output(IsSUPDecision)
    _isuse_llm           = llm.with_structured_output(IsUSEDecision)
    _rewrite_llm         = llm.with_structured_output(RewriteDecision)
    _web_rewrite_llm     = llm.with_structured_output(WebQuery)

    MAX_RETRIES       = 10   # max revise-answer loops
    MAX_REWRITE_TRIES = 3    # max vector-store query rewrites

    # ── 1. decide_retrieval ───────────────────────────────────────────────
    def decide_retrieval(state: RAGState):
        decision: RetrieveDecision = _should_retrieve_llm.invoke(
            DECIDE_RETRIEVAL_PROMPT.format_messages(question=state["question"])
        )
        return {"need_retrieval": decision.should_retrieve}

    # ── 2. generate_direct ────────────────────────────────────────────────
    def generate_direct(state: RAGState):
        out = llm.invoke(
            DIRECT_GENERATION_PROMPT.format_messages(question=state["question"])
        )
        return {"answer": out.content}

    # ── 3. retrieve (vector store) ────────────────────────────────────────
    def retrieve(state: RAGState):
        q = state.get("retrieval_query") or state["question"]
        return {"docs": retriever.invoke(q)}

    # ── 4. is_relevant (filter retrieved docs) ────────────────────────────
    def is_relevant(state: RAGState):
        relevant_docs: List[Document] = []
        for doc in state.get("docs", []):
            decision: RelevanceDecision = _relevance_llm.invoke(
                IS_RELEVANT_PROMPT.format_messages(
                    question=state["question"],
                    document=doc.page_content,
                )
            )
            if decision.is_relevant:
                relevant_docs.append(doc)
        return {"relevant_docs": relevant_docs}

    # ── 5. generate_from_context ──────────────────────────────────────────
    def generate_from_context(state: RAGState):
        context = "\n\n---\n\n".join(
            [d.page_content for d in state.get("relevant_docs", [])]
        ).strip()
        if not context:
            return {"answer": "No answer found.", "context": ""}
        out = llm.invoke(
            RAG_GENERATION_PROMPT.format_messages(
                question=state["question"],
                context=context,
            )
        )
        return {"answer": out.content, "context": context}

    # ── 6. no_answer_found ────────────────────────────────────────────────
    def no_answer_found(state: RAGState):
        return {"answer": "No answer found.", "context": ""}

    # ── 7. is_sup (grounding check) ───────────────────────────────────────
    def is_sup(state: RAGState):
        decision: IsSUPDecision = _issup_llm.invoke(
            IS_SUP_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        return {"issup": decision.issup, "evidence": decision.evidence}

    # ── 8. accept_answer (pass-through) ──────────────────────────────────
    def accept_answer(state: RAGState):
        return {}   # keep answer as-is; proceed to is_use

    # ── 9. revise_answer ──────────────────────────────────────────────────
    def revise_answer(state: RAGState):
        out = llm.invoke(
            REVISE_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
                context=state.get("context", ""),
            )
        )
        return {
            "answer": out.content,
            "retries": state.get("retries", 0) + 1,
        }

    # ── 10. is_use (usefulness check) ────────────────────────────────────
    def is_use(state: RAGState):
        decision: IsUSEDecision = _isuse_llm.invoke(
            IS_USE_PROMPT.format_messages(
                question=state["question"],
                answer=state.get("answer", ""),
            )
        )
        return {"isuse": decision.isuse, "use_reason": decision.reason}

    # ── 11. rewrite_question (VS query rewrite) ───────────────────────────
    def rewrite_question(state: RAGState):
        decision: RewriteDecision = _rewrite_llm.invoke(
            REWRITE_FOR_RETRIEVAL_PROMPT.format_messages(
                question=state["question"],
                retrieval_query=state.get("retrieval_query", ""),
                answer=state.get("answer", ""),
            )
        )
        return {
            "retrieval_query": decision.retrieval_query,
            "rewrite_tries": state.get("rewrite_tries", 0) + 1,
            "docs": [],
            "relevant_docs": [],
            "context": "",
        }

    # ── 12. rewrite_web_query ─────────────────────────────────────────────
    def rewrite_web_query(state: RAGState):
        out = _web_rewrite_llm.invoke(
            REWRITE_FOR_WEB_PROMPT.format_messages(question=state["question"])
        )
        return {"web_query": out.query}

    # ── 13. web_search ────────────────────────────────────────────────────
    def web_search(state: RAGState):
        if tavily_tool is None:
            # No web search configured – return empty docs so we fall to no_answer_found
            return {"docs": [], "used_web_search": False}

        q = state.get("web_query") or state["question"]
        results = tavily_tool.invoke({"query": q})

        docs: List[Document] = []
        for r in results or []:
            title   = r.get("title", "")
            url     = r.get("url", "")
            content = r.get("content", "") or r.get("snippet", "")
            text    = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": "web", "url": url, "title": title},
                )
            )
        return {"docs": docs, "used_web_search": True}

    # ─── Conditional routers ──────────────────────────────────────────────

    def route_after_decide(state: RAGState) -> Literal["generate_direct", "retrieve"]:
        return "retrieve" if state["need_retrieval"] else "generate_direct"

    def route_after_relevance(
        state: RAGState,
    ) -> Literal["generate_from_context", "rewrite_web_query"]:
        if state.get("relevant_docs"):
            return "generate_from_context"
        return "rewrite_web_query"

    def route_after_relevance_web(
        state: RAGState,
    ) -> Literal["generate_from_context", "no_answer_found"]:
        """After web search we only give one more chance."""
        if state.get("relevant_docs"):
            return "generate_from_context"
        return "no_answer_found"

    def route_after_issup(
        state: RAGState,
    ) -> Literal["accept_answer", "revise_answer"]:
        if state.get("issup") == "fully_supported":
            return "accept_answer"
        if state.get("retries", 0) >= MAX_RETRIES:
            return "accept_answer"
        return "revise_answer"

    def route_after_isuse(
        state: RAGState,
    ) -> Literal["END", "rewrite_question", "no_answer_found"]:
        if state.get("isuse") == "useful":
            return "END"
        if state.get("rewrite_tries", 0) >= MAX_REWRITE_TRIES:
            return "no_answer_found"
        return "rewrite_question"

    return dict(
        # nodes
        decide_retrieval       = decide_retrieval,
        generate_direct        = generate_direct,
        retrieve               = retrieve,
        is_relevant            = is_relevant,
        generate_from_context  = generate_from_context,
        no_answer_found        = no_answer_found,
        is_sup                 = is_sup,
        accept_answer          = accept_answer,
        revise_answer          = revise_answer,
        is_use                 = is_use,
        rewrite_question       = rewrite_question,
        rewrite_web_query      = rewrite_web_query,
        web_search             = web_search,
        # routers
        route_after_decide          = route_after_decide,
        route_after_relevance       = route_after_relevance,
        route_after_relevance_web   = route_after_relevance_web,
        route_after_issup           = route_after_issup,
        route_after_isuse           = route_after_isuse,
    )
