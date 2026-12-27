"""Unit tests for Synthesizer prompt building."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from agentic_rag.models import PipelineContext
from agentic_rag.pipeline.synthesizer import Synthesizer
from agentic_rag.models import SearchResult


def _sr(
    id: str = "",
    title: str = "",
    source: str = "",
    content: str = "",
    score: float = 0.0,
    similarity: float | None = None,
) -> SearchResult:
    return SearchResult(id, title, source, content, score, similarity)


def _ctx() -> PipelineContext:
    return PipelineContext(
        query="q",
        chat_history=[],
        results=[_sr(title="T", source="s", content="body")],
        final_answer=None,
        error=None,
        tool_calls=0,
        max_tool_calls=3,
    )


def _llm() -> MagicMock:
    llm = MagicMock()
    llm.chat = AsyncMock(return_value="answer")
    return llm


def _prompt(llm: MagicMock) -> str:
    return str(llm.chat.await_args.args[0])


@pytest.mark.asyncio
async def test_chat_history_rendered_in_prompt() -> None:
    from agentic_rag.models import ChatMessage

    ctx = _ctx()
    ctx.chat_history = [ChatMessage("user", "earlier q"), ChatMessage("assistant", "")]
    llm = _llm()
    await Synthesizer(llm).synthesize("q", ctx)
    assert "Conversation so far:\nuser: earlier q" in _prompt(llm)
    assert "assistant:" not in _prompt(llm)  # empty turns skipped
