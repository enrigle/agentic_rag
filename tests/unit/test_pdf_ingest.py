"""PDFs are read only on allow-listed pages; every other PDF stays unopened."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agentic_rag.config import IngestionConfig, load_config
from agentic_rag.ingestion.chunker import TextBlock
from agentic_rag.ingestion.notion import NotionIngester, PageFetchError, _pdf_lines

_DOWNLOAD = "agentic_rag.ingestion.notion._download"
_COLLECT = "agentic_rag.ingestion.notion.async_collect_paginated_api"


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 200]/Contents 4 0 R"
        b"/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n"
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % xref


def _block(kind: str, name: str) -> dict[str, Any]:
    file = {"url": f"https://files/{name}?sig=1"}
    return {"id": name, "type": kind, kind: {"name": name, "file": file}}


async def _fetch(
    blocks: list[dict[str, Any]], download: MagicMock, read_pdfs: bool
) -> list[TextBlock]:
    with patch("agentic_rag.ingestion.notion.chromadb.PersistentClient"):
        ing = NotionIngester(MagicMock(), MagicMock())
    with (
        patch(_COLLECT, AsyncMock(return_value=blocks)),
        patch(_DOWNLOAD, download),
        patch("agentic_rag.ingestion.notion.asyncio.sleep", AsyncMock()),
    ):
        return await ing._fetch_text_from_blocks(
            MagicMock(), None, "b", read_pdfs=read_pdfs
        )


def test_pdf_lines_reads_text() -> None:
    assert _pdf_lines(_pdf("close valve 3")) == ["close valve 3"]


@pytest.mark.parametrize("kind", ["pdf", "file"])
async def test_pdf_on_allowed_page_is_read(kind: str) -> None:
    download = MagicMock(return_value=_pdf("close valve 3"))
    lines = await _fetch([_block(kind, "pool.pdf")], download, read_pdfs=True)
    assert [b.text for b in lines] == ["[PDF: pool.pdf]", "close valve 3"]


@pytest.mark.parametrize("kind", ["pdf", "file"])
async def test_pdf_on_other_page_is_never_downloaded(kind: str) -> None:
    download = MagicMock()
    assert await _fetch([_block(kind, "tax.pdf")], download, read_pdfs=False) == []
    download.assert_not_called()


async def test_other_file_types_are_never_downloaded() -> None:
    download = MagicMock()
    assert await _fetch([_block("file", "a.xlsx")], download, read_pdfs=True) == []
    download.assert_not_called()


@pytest.mark.parametrize("result", [OSError("403"), b"not a pdf"])
async def test_unreadable_pdf_raises_so_the_old_copy_stays(result: Any) -> None:
    effect = result if isinstance(result, Exception) else None
    download = MagicMock(side_effect=effect, return_value=result)
    with pytest.raises(PageFetchError):
        await _fetch([_block("pdf", "pool.pdf")], download, read_pdfs=True)


def test_allow_list_is_empty_by_default_and_ignores_dashes() -> None:
    assert IngestionConfig().allows_pdfs("a-1") is False
    config = IngestionConfig(pdf_page_ids=["AB-12"])
    assert config.allows_pdfs("ab12") and not config.allows_pdfs("b12")


@pytest.mark.parametrize("value", ["abc", "[1]"])
def test_bad_allow_list_is_rejected(tmp_path: Path, value: str) -> None:
    # A plain string would match page ids by substring: fail instead.
    path = tmp_path / "c.yaml"
    path.write_text(f"ingestion:\n  pdf_page_ids: {value}\n")
    with pytest.raises(ValueError, match="pdf_page_ids"):
        load_config(path)


def test_empty_yaml_key_means_no_pdfs(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("ingestion:\n  pdf_page_ids:\n")
    assert load_config(path).ingestion.pdf_page_ids == []


async def test_pdf_block_without_pdf_suffix_is_read() -> None:
    download = MagicMock(return_value=_pdf("close valve 3"))
    lines = await _fetch([_block("pdf", "2301.00001")], download, read_pdfs=True)
    assert lines[-1].text == "close valve 3"


@pytest.mark.parametrize(
    ("synced_from", "downloads"), [({"block_id": "other"}, 0), (None, 1)]
)
async def test_pdf_synced_from_another_page_is_not_read(
    synced_from: dict[str, str] | None, downloads: int
) -> None:
    synced = {
        "id": "s",
        "type": "synced_block",
        "has_children": True,
        "synced_block": {"synced_from": synced_from},
    }
    download = MagicMock(return_value=_pdf("x"))
    with patch("agentic_rag.ingestion.notion.chromadb.PersistentClient"):
        ing = NotionIngester(MagicMock(), MagicMock())
    with (
        patch(_COLLECT, AsyncMock(side_effect=[[synced], [_block("pdf", "a.pdf")]])),
        patch(_DOWNLOAD, download),
    ):
        await ing._fetch_text_from_blocks(MagicMock(), None, "b", read_pdfs=True)
    assert download.call_count == downloads
