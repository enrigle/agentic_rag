"""LLM-based answer synthesis from retrieved context."""

from __future__ import annotations

from agentic_rag.llm.base import ChatModel
from agentic_rag.catalog.select import build_catalog_prompt
from agentic_rag.catalog.store import PageCard
from agentic_rag.models import ChatMessage, PipelineContext, SearchResult
from agentic_rag.observability.langfuse import observation as _lf_obs


class Synthesizer:
    def __init__(self, llm: ChatModel) -> None:
        self._llm = llm

    async def synthesize(self, query: str, ctx: PipelineContext) -> str:
        if not ctx.results:
            return "No relevant information found for your query."

        context_blocks = "\n\n".join(
            f"[{i + 1}] {r.title}\nSource: {r.source}\n{r.content}"
            for i, r in enumerate(ctx.results)
        )

        chat_section = ""
        if ctx.chat_history:
            lines = [f"{m.role}: {m.content}" for m in ctx.chat_history if m.content]
            if lines:
                chat_section = "\n\nConversation so far:\n" + "\n".join(lines)

        prompt = (
            "You are a helpful assistant. Using the sources below, answer the question "
            "directly and concisely. Cite sources inline with [N] notation. "
            "If the sources contain relevant information, use it without disclaimers. "
            "Only say you lack information if the sources genuinely contain nothing relevant.\n\n"
            f"Context:\n{context_blocks}"
            f"{chat_section}\n\n"
            f"Question: {query}"
        )

        with _lf_obs("synthesize", as_type="generation", input={"query": query}):
            return await self._llm.chat(prompt)

    async def synthesize_catalog(
        self,
        query: str,
        history: list[ChatMessage],
        cards: list[PageCard],
        passages: list[SearchResult],
    ) -> str:
        prompt = build_catalog_prompt(query, history, cards, passages)
        with _lf_obs(
            "synthesize_catalog", as_type="generation", input={"query": query}
        ):
            return await self._llm.chat(prompt)
