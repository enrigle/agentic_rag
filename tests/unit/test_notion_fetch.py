"""NotionIngester block fetching: retries, permanent errors, tables."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from notion_client.errors import APIErrorCode, APIResponseError

from agentic_rag.ingestion.chunker import TextBlock
from agentic_rag.ingestion.notion import NotionIngester, PageFetchError

_COLLECT = "agentic_rag.ingestion.notion.async_collect_paginated_api"


def _error(code: APIErrorCode) -> APIResponseError:
    return APIResponseError(
        code=code, status=400, message="m", headers=httpx.Headers(), raw_body_text=""
    )


async def _fetch(collect: AsyncMock) -> tuple[list[TextBlock], AsyncMock]:
    with patch("agentic_rag.ingestion.notion.chromadb.PersistentClient"):
        ing = NotionIngester(MagicMock(), MagicMock())
    sleep = AsyncMock()
    with (
        patch(_COLLECT, collect),
        patch("agentic_rag.ingestion.notion.asyncio.sleep", sleep),
    ):
        return await ing._fetch_text_from_blocks(MagicMock(), None, "b1"), sleep


def _para(text: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": text,
        "type": "paragraph",
        "paragraph": {"rich_text": [{"plain_text": text}]},
        **extra,
    }


async def test_rate_limit_is_retried() -> None:
    limited = _error(APIErrorCode.RateLimited)
    lines, sleep = await _fetch(AsyncMock(side_effect=[limited, [_para("hi")]]))
    assert lines == [TextBlock("paragraph", "hi")]
    assert sleep.await_count == 1


async def test_lasting_failure_raises_even_in_nested_blocks() -> None:
    limited = _error(APIErrorCode.RateLimited)
    collect = AsyncMock(side_effect=[[_para("hi", has_children=True)]] + [limited] * 9)
    with pytest.raises(PageFetchError):
        await _fetch(collect)


async def test_block_without_access_is_skipped_not_fatal() -> None:
    # Retrying never helps here; the rest of the page must still be indexed.
    denied = _error(APIErrorCode.ObjectNotFound)
    collect = AsyncMock(side_effect=[[_para("hi", has_children=True)], denied])
    lines, sleep = await _fetch(collect)
    assert lines == [TextBlock("paragraph", "hi")]
    sleep.assert_not_awaited()


async def test_page_without_access_raises_instead_of_looking_empty() -> None:
    denied = _error(APIErrorCode.RestrictedResource)
    with pytest.raises(PageFetchError):
        await _fetch(AsyncMock(side_effect=denied))


async def test_table_without_access_is_skipped_not_fatal() -> None:
    denied = _error(APIErrorCode.ObjectNotFound)
    table = {"id": "t", "type": "table", "table": {}}
    lines, _ = await _fetch(AsyncMock(side_effect=[[table, _para("hi")], denied]))
    assert lines == [TextBlock("paragraph", "hi")]


async def test_table_rows_become_text() -> None:
    table = {
        "id": "t",
        "type": "table",
        "has_children": True,
        "table": {"has_column_header": True},
    }
    rows = [
        {"type": "table_row", "table_row": {"cells": [[{"plain_text": c}] for c in r]}}
        for r in (["Skill", "Use"], ["refactor", "clean code"])
    ]
    lines, _ = await _fetch(AsyncMock(side_effect=[[table], rows]))
    assert lines == [TextBlock("paragraph", "Skill: refactor | Use: clean code")]
