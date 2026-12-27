"""Pure helpers that turn page fields, tables and links into indexable text."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_rag.ingestion.page_content import (
    clean_url,
    display_title,
    link_text,
    field_lines,
    table_lines,
)


def _text(value: str) -> list[dict[str, Any]]:
    return [{"plain_text": value}]


def _row(*cells: str) -> dict[str, Any]:
    return {
        "type": "table_row",
        "table_row": {"cells": [_text(c) if c else [] for c in cells]},
    }


def test_field_lines_keeps_readable_values_only() -> None:
    page = {
        "properties": {
            "Name": {"type": "title", "title": _text("T")},
            "Type": {"type": "select", "select": {"name": "DS"}},
            "Status": {"type": "status", "status": {"name": "Done"}},
            "Tags": {"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]},
            "Link": {"type": "url", "url": "https://x.dev"},
            " ": {"type": "rich_text", "rich_text": _text("note")},
            "Score": {"type": "number", "number": 0},
            "When": {"type": "date", "date": {"start": "2026-01-02"}},
            "Empty": {"type": "select", "select": None},
            "Files": {"type": "files", "files": [{"name": "tax.pdf"}]},
            "Mail": {"type": "email", "email": "a@b.c"},
            "Made": {"type": "created_time", "created_time": "2026"},
        }
    }  # fmt: skip
    assert field_lines(page) == [
        "Type: DS",
        "Status: Done",
        "Tags: a, b",
        "Link: https://x.dev",
        "note",
        "Score: 0",
        "When: 2026-01-02",
    ]


def _page(title: str, **props: Any) -> dict[str, Any]:
    return {"properties": {"t": {"type": "title", "title": _text(title)}, **props}}


def test_display_title_falls_back_to_link_or_text_of_untitled_page() -> None:
    url = {"type": "url", "url": "https://x.dev"}
    kind = {"type": "select", "select": {"name": "DS"}}
    assert display_title(_page("pH y cloro ", Link=url)) == "pH y cloro "
    assert display_title(_page("  ", Type=kind, Link=url)) == "https://x.dev"
    assert display_title(_page("", Type=kind)) == ""


def test_table_lines_repeat_column_names() -> None:
    rows = [
        _row("Pattern", "Cadence", ""),
        _row("PR Babysitter", "5m", "x"),
        _row("", ""),
    ]
    assert table_lines(rows, has_header=True) == [
        "Pattern: PR Babysitter | Cadence: 5m | x"
    ]
    assert table_lines(rows, has_header=False) == [
        "Pattern | Cadence",
        "PR Babysitter | 5m | x",
    ]


def test_table_with_only_a_header_row_keeps_it() -> None:
    assert table_lines([_row("A", "B")], has_header=True) == ["A | B"]


@pytest.mark.parametrize("kind", ["bookmark", "embed", "link_preview"])
def test_link_text_joins_caption_and_url(kind: str) -> None:
    block = {"type": kind, kind: {"url": "https://x.dev", "caption": _text("Docs")}}
    assert link_text(block) == "Docs https://x.dev"
    assert link_text({"type": kind, kind: {"url": "https://x.dev"}}) == "https://x.dev"


def test_link_text_ignores_other_blocks() -> None:
    assert link_text({"type": "file", "file": {"name": "tax.pdf"}}) == ""


def test_clean_url_unwraps_linkedin_redirect() -> None:
    wrapped = "https://www.linkedin.com/safety/go/?url=https%3A%2F%2Fgithub%2Ecom%2Fa&urlhash=z"
    assert clean_url(wrapped) == "https://github.com/a"
    assert (
        clean_url("https://x.dev/?url=https://y.dev")
        == "https://x.dev/?url=https://y.dev"
    )
