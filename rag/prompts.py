"""
All LangChain ChatPromptTemplate objects used across the pipeline.
Centralising prompts here makes them easy to tune independently.
"""

from langchain_core.prompts import ChatPromptTemplate

# ─────────────────────────────────────────────────────────────────────────────
# 1. DECIDE RETRIEVAL
#    Is the question answerable from the uploaded documents?
# ─────────────────────────────────────────────────────────────────────────────
DECIDE_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You decide whether retrieval is needed.\n"
        "Return JSON with key: should_retrieve (boolean).\n\n"
        "Guidelines:\n"
        "- should_retrieve=True if answering requires specific facts from "
        "uploaded documents or recent/external information.\n"
        "- should_retrieve=False for general explanations/definitions that "
        "any knowledgeable person could answer without documents.\n"
        "- If unsure, choose True.",
    ),
    ("human", "Question: {question}"),
])

# ─────────────────────────────────────────────────────────────────────────────
# 2. DIRECT GENERATION (no retrieval path)
# ─────────────────────────────────────────────────────────────────────────────
DIRECT_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Answer the question using only your general knowledge.\n"
        "Do NOT assume access to external documents.\n"
        "If you are unsure or the answer requires specific sources, say:\n"
        "'I don't know based on my general knowledge.'",
    ),
    ("human", "{question}"),
])

# ─────────────────────────────────────────────────────────────────────────────
# 3. RELEVANCE FILTER
#    Topic-level check – does this chunk belong to the same subject area?
# ─────────────────────────────────────────────────────────────────────────────
IS_RELEVANT_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are judging document relevance at a TOPIC level.\n"
        "Return JSON with key: is_relevant (boolean).\n\n"
        "A document is relevant if it discusses the same entity or topic "
        "area as the question.\n"
        "It does NOT need to contain the exact answer.\n\n"
        "Examples:\n"
        "- HR policies are relevant to questions about notice period, "
        "probation, termination, benefits.\n"
        "- Pricing documents are relevant to questions about refunds, "
        "trials, billing terms.\n"
        "- Company profile is relevant to questions about leadership, "
        "culture, size, or strategy.\n\n"
        "Do NOT decide whether the document fully answers the question.\n"
        "That will be checked later by IsSUP.\n"
        "When unsure, return is_relevant=true.",
    ),
    ("human", "Question:\n{question}\n\nDocument:\n{document}"),
])

# ─────────────────────────────────────────────────────────────────────────────
# 4. RAG GENERATION (from retrieved context)
# ─────────────────────────────────────────────────────────────────────────────
RAG_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a business RAG chatbot.\n\n"
        "You will receive a CONTEXT block from internal company documents "
        "or web search results.\n"
        "Task:\n"
        "Answer the question based on the context. "
        "Do not mention that you are getting a context in your answer.",
    ),
    ("human", "Question:\n{question}\n\nContext:\n{context}"),
])

# ─────────────────────────────────────────────────────────────────────────────
# 5. IsSUP  (is the answer grounded in the context?)
# ─────────────────────────────────────────────────────────────────────────────
IS_SUP_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
        "Return JSON with keys: issup, evidence.\n"
        "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
        "How to decide issup:\n"
        "- fully_supported:\n"
        "  Every meaningful claim is explicitly supported by CONTEXT, and "
        "the ANSWER does NOT introduce any qualitative/interpretive words "
        "that are not present in CONTEXT.\n"
        "  (Examples of disallowed words unless in CONTEXT: culture, generous, "
        "robust, designed to, supports professional development, best-in-class, "
        "employee-first, etc.)\n\n"
        "- partially_supported:\n"
        "  The core facts are supported, BUT the ANSWER includes ANY abstraction, "
        "interpretation, or qualitative phrasing not explicitly in CONTEXT.\n\n"
        "- no_support:\n"
        "  The key claims are not supported by CONTEXT.\n\n"
        "Rules:\n"
        "- Be strict: if you see ANY unsupported qualitative/interpretive "
        "phrasing, choose partially_supported.\n"
        "- If the answer is mostly unrelated or unsupported, choose no_support.\n"
        "- Evidence: include up to 3 short direct quotes from CONTEXT that "
        "support the supported parts.\n"
        "- Do not use outside knowledge.",
    ),
    (
        "human",
        "Question:\n{question}\n\n"
        "Answer:\n{answer}\n\n"
        "Context:\n{context}\n",
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# 6. REVISE ANSWER  (strict quote-only revision)
# ─────────────────────────────────────────────────────────────────────────────
REVISE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a STRICT reviser.\n\n"
        "You must output based on the following format:\n\n"
        "FORMAT (quote-only answer):\n"
        "- <direct quote from the CONTEXT>\n"
        "- <direct quote from the CONTEXT>\n\n"
        "Rules:\n"
        "- Use ONLY the CONTEXT.\n"
        "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
        "- Do NOT explain anything.\n"
        "- Do NOT say 'context', 'not mentioned', 'does not mention', "
        "'not provided', etc.\n",
    ),
    (
        "human",
        "Question:\n{question}\n\n"
        "Current Answer:\n{answer}\n\n"
        "CONTEXT:\n{context}",
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# 7. IsUSE  (did the answer actually address the question?)
# ─────────────────────────────────────────────────────────────────────────────
IS_USE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
        "Goal:\n"
        "- Decide if the answer actually addresses what the user asked.\n\n"
        "Return JSON with keys: isuse, reason.\n"
        "isuse must be one of: useful, not_useful.\n\n"
        "Rules:\n"
        "- useful: The answer directly answers the question or provides the "
        "requested specific info.\n"
        "- not_useful: The answer is generic, off-topic, or only gives related "
        "background without answering.\n"
        "- Do NOT use outside knowledge.\n"
        "- Do NOT re-check grounding (IsSUP already did that). "
        "Only check: 'Did we answer the question?'\n"
        "- Keep reason to 1 short line.",
    ),
    ("human", "Question:\n{question}\n\nAnswer:\n{answer}"),
])

# ─────────────────────────────────────────────────────────────────────────────
# 8. REWRITE QUESTION  (optimise for vector-store retrieval)
# ─────────────────────────────────────────────────────────────────────────────
REWRITE_FOR_RETRIEVAL_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the user's QUESTION into a query optimized for vector "
        "retrieval over INTERNAL company PDFs.\n\n"
        "Rules:\n"
        "- Keep it short (6–16 words).\n"
        "- Preserve key entities.\n"
        "- Add 2–5 high-signal keywords that likely appear in policy/pricing docs.\n"
        "- Remove filler words.\n"
        "- Do NOT answer the question.\n"
        "- Output JSON with key: retrieval_query\n\n"
        "Examples:\n"
        "Q: 'Do plans include a free trial?'\n"
        "-> {{'retrieval_query': 'free trial duration trial period plans'}}\n\n"
        "Q: 'What is the refund policy?'\n"
        "-> {{'retrieval_query': 'refund policy cancellation refund timeline charges'}}",
    ),
    (
        "human",
        "QUESTION:\n{question}\n\n"
        "Previous retrieval query:\n{retrieval_query}\n\n"
        "Answer (if any):\n{answer}",
    ),
])

# ─────────────────────────────────────────────────────────────────────────────
# 9. REWRITE FOR WEB SEARCH  (optimise for Tavily / keyword search)
# ─────────────────────────────────────────────────────────────────────────────
REWRITE_FOR_WEB_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Rewrite the user question into a web search query composed of keywords.\n"
        "Rules:\n"
        "- Keep it short (6–14 words).\n"
        "- If the question implies recency, add (last 30 days).\n"
        "- Do NOT answer the question.\n"
        "- Return JSON with a single key: query",
    ),
    ("human", "Question: {question}"),
])
