"""Pure helpers that turn page fields, tables and link blocks into text."""

from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlparse

from agentic_rag.ingestion.chunker import _get_title

LINK_BLOCK_TYPES = {"bookmark", "embed", "link_preview"}


def _plain(rich_text: list[dict[str, Any]]) -> str:
    return "".join(rt.get("plain_text", "") for rt in rich_text).strip()


def clean_url(url: str) -> str:
    """Unwrap LinkedIn's redirect, whose tracking codes hide the real address."""
    parts = urlparse(url)
    if parts.netloc == "www.linkedin.com" and parts.path.startswith("/safety/go"):
        return parse_qs(parts.query).get("url", [url])[0]
    return url


def _field_value(prop: dict[str, Any]) -> str:
    """Readable value of one Notion property, or "" for empty and other types.

    Files, email, phone and people are left out on purpose: they can be personal.
    """
    kind = prop.get("type", "")
    value = prop.get(kind)
    if value is None:
        return ""
    if kind in ("select", "status"):
        return str(value.get("name", ""))
    if kind == "multi_select":
        return ", ".join(v.get("name", "") for v in value)
    if kind == "url":
        return clean_url(value)
    if kind == "rich_text":
        return _plain(value)
    if kind == "number":
        return str(value)
    if kind == "date":
        return str(value.get("start") or "")
    return ""


def _label(name: str, value: str) -> str:
    return f"{name}: {value}" if name else value


def field_lines(page: dict[str, Any]) -> list[str]:
    """One "name: value" line per filled, readable field except the title."""
    return [
        _label(name.strip(), value)
        for name, prop in page.get("properties", {}).items()
        if (value := _field_value(prop))
    ]


def display_title(page: dict[str, Any]) -> str:
    """The page title, or the first link or text field of an untitled page."""
    title = _get_title(page)
    if title.strip():
        return title
    for prop in page.get("properties", {}).values():
        if prop.get("type") in ("url", "rich_text") and (value := _field_value(prop)):
            return value
    return ""


def table_lines(rows: list[dict[str, Any]], has_header: bool) -> list[str]:
    """One line per row. With a header, each cell carries its column name."""
    table = [
        [_plain(cell) for cell in row.get("table_row", {}).get("cells", [])]
        for row in rows
    ]
    header: list[str] = []
    if has_header and len(table) > 1:
        header, table = table[0], table[1:]
    lines: list[str] = []
    for cells in table:
        names = header + [""] * (len(cells) - len(header))
        line = " | ".join(_label(n, c) for n, c in zip(names, cells) if c)
        if line:
            lines.append(line)
    return lines


def link_text(block: dict[str, Any]) -> str:
    """Caption and address of a bookmark, embed or link preview; else ""."""
    kind = block.get("type", "")
    if kind not in LINK_BLOCK_TYPES:
        return ""
    data = block.get(kind, {})
    return (
        f"{_plain(data.get('caption', []))} {clean_url(data.get('url') or '')}".strip()
    )
