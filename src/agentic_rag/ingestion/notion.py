"""Notion → ChromaDB ingestion via NotionIngester."""

import asyncio
import functools
import io
import logging
import os
import urllib.request
from typing import Any, Mapping
from urllib.parse import unquote, urlparse

import chromadb
import ollama
import pytesseract
from dotenv import load_dotenv
from PIL import Image
from pypdf import PdfReader
from notion_client import AsyncClient
from notion_client.errors import APIErrorCode, APIResponseError
from notion_client.helpers import async_collect_paginated_api

from agentic_rag.catalog.generate import (
    apply_tag_map,
    build_tag_merge_prompt,
    fields_only_card,
    generate_card_fields,
    parse_tag_map,
)
from agentic_rag.catalog.store import CardStore, PageCard
from agentic_rag.config import RAGConfig
from agentic_rag.ingestion.base import BaseIngester, IngestStats
from agentic_rag.ingestion.chunker import (
    TextBlock,
    _chunk_text,
    _extract_plain_text,
)
from agentic_rag.ingestion.page_content import (
    display_title,
    field_lines,
    link_text,
    table_lines,
)
from agentic_rag.llm.base import ChatModel, Embedder
from agentic_rag.retrieval.bm25 import BM25Retriever

logger = logging.getLogger(__name__)

# Bump when the stored-document format changes so incremental ingest re-embeds
# pages indexed under an older format even if their last_edited_time is unchanged.
# 2 = page title prepended to each chunk (searchable by vector + BM25).
# 3 = page fields, tables and links indexed; pages without body text included.
INDEX_DOC_FORMAT = 3

_FETCH_ATTEMPTS = 5
# Retrying cannot fix these: Notion will not serve the block to this token.
_NO_ACCESS = {
    APIErrorCode.ObjectNotFound,
    APIErrorCode.RestrictedResource,
    APIErrorCode.ValidationError,
}


class PageFetchError(RuntimeError):
    """A page could not be read completely, so it must not replace the old copy."""


def _download(url: str) -> bytes:
    """Fetch file bytes (blocking; run in an executor)."""
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.read()  # type: ignore[no-any-return]


def _pdf_lines(data: bytes) -> list[str]:
    """Non-empty text lines of a PDF (blocking; run in an executor)."""
    pages = PdfReader(io.BytesIO(data)).pages
    text = "\n".join(page.extract_text() for page in pages)
    return [line.strip() for line in text.splitlines() if line.strip()]


def _ocr_image(image_bytes: bytes) -> str:
    """Extract visible text with Tesseract (blocking; run in an executor)."""
    text: str = pytesseract.image_to_string(Image.open(io.BytesIO(image_bytes)))
    return text.strip()


class NotionIngester(BaseIngester):
    """Fetches pages from Notion, chunks them, embeds via an Embedder, and upserts into ChromaDB.

    Image captioning uses ollama.AsyncClient directly because Embedder.embed()
    does not support vision/multimodal inputs.
    """

    def __init__(
        self,
        config: RAGConfig,
        llm: Embedder,
        chat_llm: ChatModel | None = None,
        card_store: CardStore | None = None,
    ) -> None:
        self._config = config
        self._llm = llm
        self._chat_llm = chat_llm
        self._card_store = card_store
        self.card_failures = 0
        self.page_failures = 0
        self._consecutive_failures = 0
        self._card_calls = 0
        self._cards_stopped = False
        self._image_failures = 0
        self._chroma = chromadb.PersistentClient(path=str(config.chroma_path))
        self._collection = self._chroma.get_or_create_collection(
            name=config.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def ingest(self, full: bool = False) -> int:
        """Fetch all Notion pages, embed their chunks, and upsert into ChromaDB.

        Args:
            full: If True, re-index every page regardless of last_edited_time.

        Returns:
            Total number of chunks successfully upserted.

        Raises:
            RuntimeError: If NOTION_TOKEN environment variable is not set.
        """
        # TODO: Consider supporting OAuth or other auth methods in the future
        # TODO: Consider refactoring to allow ingesting specific pages or databases instead of all pages
        load_dotenv()
        token = os.environ.get("NOTION_TOKEN")
        if not token:
            raise RuntimeError("NOTION_TOKEN environment variable is not set")

        notion = AsyncClient(auth=token)
        # ollama.AsyncClient is only needed for vision/image captioning.
        # Skip creation when vision_model is empty (e.g. Azure deployment).
        ollama_client: ollama.AsyncClient | None = (
            ollama.AsyncClient(host=self._config.llm.base_url)
            if self._config.ingestion.vision_model
            else None
        )

        logger.info("Fetching all pages from Notion...")
        pages: list[dict[str, Any]] = await async_collect_paginated_api(
            notion.search,
            query="",
            filter={"property": "object", "value": "page"},
        )
        logger.info("Found %d pages", len(pages))

        # Prune chunks for pages that no longer exist in Notion
        all_chunks = self._collection.get(include=["metadatas"])
        _metadatas: list[Mapping[str, Any]] = list(all_chunks["metadatas"] or [])
        indexed_ids = {m["page_id"] for m in _metadatas if m and "page_id" in m}
        live_ids = {p["id"] for p in pages}
        stale_ids = indexed_ids - live_ids
        if stale_ids:
            stale_chunks = self._collection.get(
                where={"page_id": {"$in": list(stale_ids)}}  # type: ignore[dict-item]
            )
            self._collection.delete(ids=stale_chunks["ids"])
            logger.info(
                "Pruned %d chunks for %d deleted pages",
                len(stale_chunks["ids"]),
                len(stale_ids),
            )

        total_chunks = 0
        self.card_failures = 0
        self.page_failures = 0
        self._consecutive_failures = 0
        self._card_calls = 0
        self._cards_stopped = False
        cards_built = 0
        card_store = self._card_store
        catalog_on = self._chat_llm is not None and card_store is not None
        tags_before = self._raw_tags() if catalog_on else set()

        for page in pages:
            page_id: str = page["id"]
            title = display_title(page)
            page_url: str = page.get(
                "url", f"https://notion.so/{page_id.replace('-', '')}"
            )
            last_edited_time: str = page.get("last_edited_time", "")

            read_pdfs = self._config.ingestion.allows_pdfs(page_id)
            existing = self._collection.get(
                where={"page_id": page_id}, include=["metadatas"]
            )
            old_meta: Mapping[str, Any] = next(iter(existing["metadatas"] or []), {})
            pdf_rule_changed = bool(old_meta) and read_pdfs != bool(
                old_meta.get("pdfs_read")
            )
            if pdf_rule_changed and not read_pdfs:
                # The page left the allow list: its PDF text goes first, so no later
                # failure (Notion, embedding, card) can leave it behind.
                self._forget_page(page_id)
            # Skip unchanged pages unless doing a full re-index
            needs_chunks = (
                full
                or pdf_rule_changed
                or old_meta.get("last_edited_time") != last_edited_time
                or old_meta.get("doc_format") != INDEX_DOC_FORMAT
            )

            needs_card = False
            if catalog_on:
                card = self._card_store.get(page_id)  # type: ignore[union-attr]
                needs_card = (
                    full
                    or pdf_rule_changed
                    or card is None
                    or card.last_edited_time != last_edited_time
                )
            if not (needs_chunks or needs_card):
                logger.debug("Page '%s' unchanged — skipping", title)
                continue

            child_ids: list[str] = []
            image_failures = self._image_failures
            try:
                body = await self._fetch_text_from_blocks(
                    notion,
                    ollama_client,
                    page_id,
                    child_ids=child_ids,
                    read_pdfs=read_pdfs,
                )
            except PageFetchError as exc:
                self.page_failures += 1
                logger.warning("Keeping the old copy of '%s': %s", title, exc)
                continue
            fields = field_lines(page)
            if not title and not body:
                logger.debug("Page %s has no title, link or text — removing", page_id)
                self._forget_page(page_id)
                continue
            if (
                not body
                and self._image_failures > image_failures
                and self._has_image_text(page_id)
            ):
                self.page_failures += 1
                logger.warning("Keeping the old copy of '%s': image unreadable", title)
                continue
            blocks = [TextBlock("paragraph", line) for line in fields] + body

            if pdf_rule_changed and card_store is not None:
                # If the new card fails, a missing card is retried; an old one is not.
                card_store.delete({page_id})
            if needs_card and await self._build_card(
                page, title, page_url, body, fields, child_ids
            ):
                cards_built += 1
            if not needs_chunks:
                continue

            chunks = _chunk_text(
                blocks,
                size=self._config.ingestion.chunk_size,
                overlap=self._config.ingestion.chunk_overlap,
            )
            if not chunks:
                # Title only, or nothing but headings (the chunker drops those).
                chunks = ["\n".join(b.text for b in blocks)]

            ids: list[str] = []
            embeddings: list[list[float]] = []
            documents: list[str] = []
            chunk_metadatas: list[dict[str, Any]] = []

            for i, chunk in enumerate(chunks):
                # Prepend the page title so it is searchable by both vector and
                # BM25 (which index the stored document). Without this, a page
                # is invisible to queries that use its name.
                doc_text = f"{title}\n\n{chunk}".strip()
                try:
                    vector: list[float] = await self._llm.embed(doc_text)
                except Exception as exc:
                    # A partial page must not replace a complete old copy.
                    logger.warning(
                        "Keeping the old copy of '%s': embedding chunk %d failed: %s",
                        title,
                        i,
                        exc,
                    )
                    self.page_failures += 1
                    ids = []
                    break

                ids.append(f"{page_id}_chunk_{i}")
                embeddings.append(vector)
                documents.append(doc_text)
                chunk_metadatas.append(
                    {
                        "title": title,
                        "source": page_url,
                        "page_id": page_id,
                        "last_edited_time": last_edited_time,
                        "doc_format": INDEX_DOC_FORMAT,
                        "pdfs_read": read_pdfs,
                    }
                )

            if ids:
                # Delete existing chunks for this page before upserting new ones.
                self._delete_page_chunks(page_id)
                self._collection.upsert(
                    ids=ids,
                    embeddings=embeddings,  # type: ignore[arg-type]
                    documents=documents,
                    metadatas=chunk_metadatas,  # type: ignore[arg-type]
                )
                total_chunks += len(ids)
                logger.info("Indexed '%s': %d chunk(s)", title, len(ids))

        if catalog_on:
            await self._finish_catalog(stale_ids, tags_before, cards_built)

        self._rebuild_bm25()
        if self.page_failures:
            logger.warning(
                "%d page(s) could not be read; the next sync tries them again",
                self.page_failures,
            )
        logger.info(
            "Done. Indexed %d pages, %d chunks into ChromaDB at %s.",
            len(pages),
            total_chunks,
            self._config.chroma_path,
        )
        return total_chunks

    def status(self) -> IngestStats:
        """Summarise what is currently indexed in the collection."""
        all_chunks = self._collection.get(include=["metadatas"])
        metadatas: list[Mapping[str, Any]] = list(all_chunks["metadatas"] or [])
        page_ids = {m["page_id"] for m in metadatas if m and "page_id" in m}
        times = sorted(
            m["last_edited_time"] for m in metadatas if m and m.get("last_edited_time")
        )
        return IngestStats(
            total_chunks=len(metadatas),
            distinct_pages=len(page_ids),
            oldest_edit=times[0] if times else None,
            newest_edit=times[-1] if times else None,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _delete_page_chunks(self, page_id: str) -> None:
        # include=[] → ids only; the stored documents are not needed here.
        existing = self._collection.get(where={"page_id": page_id}, include=[])
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])

    def _forget_page(self, page_id: str) -> None:
        """Remove the page's chunks and card now, and save the catalog."""
        self._delete_page_chunks(page_id)
        if self._card_store is not None:
            self._card_store.delete({page_id})
            self._card_store.save()

    def _has_image_text(self, page_id: str) -> bool:
        old = self._collection.get(where={"page_id": page_id}, include=["documents"])
        return any("[Image: " in doc for doc in old["documents"] or [])

    def _raw_tags(self) -> set[str]:
        assert self._card_store is not None
        return {t for c in self._card_store.all() for t in c.tags}

    async def _build_card(
        self,
        page: dict[str, Any],
        title: str,
        page_url: str,
        body: list[TextBlock],
        field_lines: list[str],
        child_ids: list[str],
    ) -> bool:
        """Build and upsert the page's card. On failure keep the old card, return False.

        Only pages with body text need the LLM.
        """
        assert self._chat_llm is not None and self._card_store is not None
        if body:
            if self._cards_stopped:
                return False
            if self._card_calls:
                await asyncio.sleep(self._config.catalog.card_delay_seconds)
            self._card_calls += 1
        try:
            if body:
                fields = await generate_card_fields(
                    self._chat_llm,
                    title,
                    "\n".join([*field_lines, *(b.text for b in body)]),
                    max_page_chars=self._config.catalog.max_page_chars,
                )
            else:
                fields = fields_only_card(field_lines)
            embedding = await self._llm.embed(f"{title}\n{fields.summary}")
        except (RuntimeError, ValueError) as exc:
            logger.warning("Card generation failed for '%s': %s", title, exc)
            self.card_failures += 1
            self._consecutive_failures += 1
            limit = self._config.catalog.max_consecutive_card_failures
            if self._consecutive_failures >= limit:
                self._cards_stopped = True
                logger.warning(
                    "Catalog: stopping card generation after %d consecutive failures "
                    "(likely Groq rate limit); remaining pages get cards next run",
                    limit,
                )
            return False
        if body:
            self._consecutive_failures = 0
        parent = page.get("parent", {})
        self._card_store.upsert(
            PageCard(
                page_id=page["id"],
                title=title,
                url=page_url,
                last_edited_time=page.get("last_edited_time", ""),
                summary=fields.summary,
                tags=fields.tags,
                items=fields.items,
                items_truncated=fields.items_truncated,
                parent_id=parent.get("page_id")
                if parent.get("type") == "page_id"
                else None,
                child_ids=child_ids,
                embedding=embedding,
            )
        )
        return True

    async def _finish_catalog(
        self, stale_ids: set[str], tags_before: set[str], cards_built: int
    ) -> None:
        """Drop stale cards, merge synonym tags if the raw tags changed, then save."""
        assert self._chat_llm is not None and self._card_store is not None
        store = self._card_store
        store.delete(stale_ids)
        raw_tags = self._raw_tags()
        if raw_tags != tags_before and not self._cards_stopped:
            tags = sorted(raw_tags)
            try:
                reply = await self._chat_llm.chat(
                    build_tag_merge_prompt(tags), json_output=True
                )
                tag_map = parse_tag_map(reply, tags)
            except (RuntimeError, ValueError) as exc:
                logger.warning("Tag merge failed, keeping unmerged tags: %s", exc)
            else:
                for card in apply_tag_map(store.all(), tag_map):
                    store.upsert(card)
        store.save()
        logger.info(
            "Catalog: %d cards built, %d failed", cards_built, self.card_failures
        )

    def _rebuild_bm25(self) -> None:
        """Rebuild BM25 index from all documents in the collection."""
        all_docs = self._collection.get(include=["documents"])
        ids: list[str] = all_docs["ids"] or []
        documents: list[str] = all_docs["documents"] or []
        if not documents:
            logger.warning("BM25: collection is empty — skipping index build")
            return
        BM25Retriever(self._config).rebuild(ids, documents)

    async def _read_pdf(self, block: dict[str, Any]) -> list[TextBlock]:
        """Text of a pdf/file block; [] if the file is not a PDF.

        Raises:
            PageFetchError: If the PDF cannot be downloaded or parsed.
        """
        data = block.get(block["type"], {})
        url = (data.get("file") or data.get("external") or {}).get("url", "")
        path = unquote(urlparse(url).path)
        name = data.get("name") or path.rsplit("/", 1)[-1]
        if block["type"] == "file" and not path.lower().endswith(".pdf"):
            return []
        loop = asyncio.get_running_loop()
        try:
            content = await loop.run_in_executor(None, _download, url)
            lines = await loop.run_in_executor(None, _pdf_lines, content)
        except Exception as exc:  # noqa: BLE001 - pypdf raises many error types
            raise PageFetchError(f"could not read PDF {name!r}: {exc}") from exc
        if not lines:
            logger.warning("PDF %r has no text (scanned?)", name)
        return [TextBlock("paragraph", t) for t in (f"[PDF: {name}]", *lines)]

    async def _caption_image(
        self, ollama_client: ollama.AsyncClient | None, url: str
    ) -> str:
        """Download an image and extract its text.

        With a vision model configured, captions via ollama (describes diagrams
        too). Otherwise falls back to Tesseract OCR — plain visible text only.

        NOTE: Uses ollama.AsyncClient directly because Embedder.embed() does not
        support vision/multimodal inputs.
        """
        try:
            loop = asyncio.get_running_loop()
            image_bytes = await loop.run_in_executor(
                None, functools.partial(_download, url)
            )

            if ollama_client is None:
                # No vision model: OCR fallback (Tesseract). Blocking, so offload.
                return await loop.run_in_executor(
                    None, functools.partial(_ocr_image, image_bytes)
                )

            response = await ollama_client.chat(
                model=self._config.ingestion.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": "Extract any text visible in this image. If it's a diagram or chart, describe what it shows. Be concise.",
                        "images": [image_bytes],
                    }
                ],
            )
            return response.message.content.strip() if response.message.content else ""
        except Exception as exc:
            self._image_failures += 1
            logger.warning("Image captioning failed (%s): %s", url, exc)
            return ""

    async def _list_children(
        self, notion: AsyncClient, block_id: str, is_page: bool = False
    ) -> list[dict[str, Any]]:
        """Child blocks, retrying with backoff. [] for a nested block without access.

        Raises:
            PageFetchError: If Notion keeps failing (rate limit, timeout, network),
                or if the token has no access to the page itself.
        """
        for attempt in range(_FETCH_ATTEMPTS):
            if attempt:
                await asyncio.sleep(2**attempt)
            try:
                children: list[dict[str, Any]] = await async_collect_paginated_api(
                    notion.blocks.children.list, block_id=block_id
                )
                return children
            except Exception as exc:  # noqa: BLE001 - any client or network error
                if isinstance(exc, APIResponseError) and exc.code in _NO_ACCESS:
                    if is_page:
                        raise PageFetchError(f"no access to {block_id}: {exc}") from exc
                    logger.warning("No access to block %s: %s", block_id, exc)
                    return []
                last_error = exc
        raise PageFetchError(f"could not read block {block_id}: {last_error}")

    async def _fetch_text_from_blocks(
        self,
        notion: AsyncClient,
        ollama_client: ollama.AsyncClient | None,
        block_id: str,
        depth: int = 0,
        max_depth: int = 10,
        child_ids: list[str] | None = None,
        read_pdfs: bool = False,
    ) -> list[TextBlock]:
        """Recursively extract typed text blocks from all Notion blocks.

        The block type lets the chunker tell headings from body text.
        """
        if depth > max_depth:
            return []

        blocks = await self._list_children(notion, block_id, is_page=depth == 0)

        typed_lines: list[TextBlock] = []
        for block in blocks:
            block_type = block.get("type", "")

            text = _extract_plain_text(block) or link_text(block)
            if text.strip():
                typed_lines.append(TextBlock(block_type, text))

            if block_type == "image":
                img = block.get("image", {})
                url = img.get("file", {}).get("url") or img.get("external", {}).get(
                    "url", ""
                )
                # No vision model → ollama_client is None → _caption_image OCRs.
                if url:
                    caption = await self._caption_image(ollama_client, url)
                    if caption:
                        typed_lines.append(
                            TextBlock("paragraph", f"[Image: {caption}]")
                        )
                continue

            # child_page: add title as a reference but skip recursing
            # (child pages are indexed separately via notion.search())
            if block_type == "child_page":
                if child_ids is not None:
                    child_ids.append(block["id"])
                child_title = block.get("child_page", {}).get("title", "")
                if child_title:
                    typed_lines.append(
                        TextBlock("paragraph", f"[Sub-page: {child_title}]")
                    )
                continue

            if block_type in ("pdf", "file"):
                if read_pdfs:
                    typed_lines.extend(await self._read_pdf(block))
                continue

            if block_type == "table":
                rows = await self._list_children(notion, block["id"])
                has_header = bool(block.get("table", {}).get("has_column_header"))
                typed_lines.extend(
                    TextBlock("paragraph", line)
                    for line in table_lines(rows, has_header)
                )
                continue

            # child_database: skip content, just note its existence
            if block_type == "child_database":
                continue

            # A synced copy shows blocks of another page, which may not be allowed.
            synced = block.get("synced_block") or {}
            nested_pdfs = read_pdfs and not synced.get("synced_from")

            # Recursively fetch nested children (toggles, callouts, nested lists, etc.)
            if block.get("has_children"):
                child_blocks = await self._fetch_text_from_blocks(
                    notion,
                    ollama_client,
                    block["id"],
                    depth + 1,
                    max_depth,
                    child_ids,
                    nested_pdfs,
                )
                typed_lines.extend(child_blocks)

        return typed_lines
