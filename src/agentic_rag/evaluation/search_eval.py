"""Search-only eval: is the right page found, and at which rank? No LLM calls."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from agentic_rag.models import SearchResult

# Question id -> rank of the first expected page (1 = top), None = not found.
Ranks = dict[str, int | None]


class NoteSearcher(Protocol):
    async def search_notes(
        self, query: str, translated_query: str | None = None
    ) -> list[SearchResult]: ...


@dataclass(frozen=True)
class SearchItem:
    id: str
    query: str
    expected_pages: list[str]  # any of these pages counts as found
    # Written by hand: the router's translation needs an LLM and varies per run.
    translated_query: str | None = None
    # When set, the page counts only if this text is in what the LLM would get.
    expected_text: str | None = None


@dataclass(frozen=True)
class SearchSummary:
    total: int
    first: int  # questions with the right page at rank 1
    found: int
    mrr: float  # mean of 1/rank, 0 for a miss


def _item_from_dict(raw: dict[str, Any]) -> SearchItem:
    item_id, query = raw.get("id"), raw.get("query")
    pages = raw.get("expected_pages")
    translated, text = raw.get("translated_query"), raw.get("expected_text")
    if not isinstance(item_id, str) or not item_id:
        raise ValueError(f"search item needs a non-empty string 'id': {raw!r}")
    if not isinstance(query, str) or not query:
        raise ValueError(f"search item {item_id!r} needs a non-empty string 'query'")
    if (
        not isinstance(pages, list)
        or not pages
        or not all(isinstance(p, str) for p in pages)
    ):
        raise ValueError(f"search item {item_id!r} needs 'expected_pages' strings")
    if translated is not None and not isinstance(translated, str):
        raise ValueError(f"search item {item_id!r}: 'translated_query' must be text")
    if text is not None and (not isinstance(text, str) or not text):
        raise ValueError(
            f"search item {item_id!r}: 'expected_text' must be non-empty text"
        )
    return SearchItem(item_id, query, pages, translated, text)


def load_items(path: Path) -> list[SearchItem]:
    items = [_item_from_dict(raw) for raw in json.loads(path.read_text())]
    if not items:
        raise ValueError(f"no search items in {path}")
    if len({i.id for i in items}) != len(items):
        raise ValueError(f"duplicate ids in {path}")
    return items


def page_rank(
    results: list[SearchResult], expected_pages: list[str], text: str | None = None
) -> int | None:
    wanted = {p.strip() for p in expected_pages}
    needle = (text or "").lower()
    return next(
        (
            n
            for n, r in enumerate(results, 1)
            if r.title.strip() in wanted and needle in r.content.lower()
        ),
        None,
    )


def summarize(ranks: Ranks) -> SearchSummary:
    hits = [r for r in ranks.values() if r is not None]
    return SearchSummary(
        total=len(ranks),
        first=hits.count(1),
        found=len(hits),
        mrr=sum(1 / r for r in hits) / len(ranks),
    )


def _show(rank: int | None) -> str:
    return "not found" if rank is None else str(rank)


def compare_ranks(old: Ranks, new: Ranks) -> tuple[list[str], list[str]]:
    """(worse, better) lines against the baseline. Questions new to it never count."""
    worse: list[str] = []
    better: list[str] = []
    for item_id, before in old.items():
        if item_id not in new:
            worse.append(f"{item_id}: question removed")
            continue
        after = new[item_id]
        if before == after:
            continue
        line = f"{item_id}: {_show(before)} -> {_show(after)}"
        if after is None or (before is not None and after > before):
            worse.append(line)
        else:
            better.append(line)
    return worse, better


def _report_changes(old: Ranks, new: Ranks) -> bool:
    """Print what changed since the baseline. True if any question got worse."""
    worse, better = compare_ranks(old, new)
    for line in worse:
        print(f"WORSE {line}")
    for line in better:
        print(f"BETTER {line}")
    print(f"MRR: {summarize(old).mrr:.3f} -> {summarize(new).mrr:.3f}")
    verdict = "WORSE" if worse else "BETTER" if better else "NO CHANGE"
    print(f"Verdict: {verdict} (keep a search change only if BETTER)")
    return bool(worse)


async def run_search_eval(
    searcher: NoteSearcher, items_path: Path, baseline_path: Path, save: bool = False
) -> int:
    """Print ranks and changes since the baseline. Return 1 if any got worse.

    With save, the new ranks become the baseline; a run that finds nothing is
    refused, because a baseline of misses can never get worse.
    """
    ranks: Ranks = {}
    for item in load_items(items_path):
        results = await searcher.search_notes(item.query, item.translated_query)
        ranks[item.id] = page_rank(results, item.expected_pages, item.expected_text)
        print(f"{_show(ranks[item.id]):>9}  {item.id}")
    s = summarize(ranks)
    print(f"rank 1: {s.first}/{s.total}  found: {s.found}/{s.total}  MRR: {s.mrr:.3f}")

    worse = False
    if baseline_path.exists():
        worse = _report_changes(json.loads(baseline_path.read_text()), ranks)
    elif not save:
        print("No baseline yet: run again with --save")
    if not save:
        return 1 if worse else 0
    if s.found == 0:
        print("Baseline not saved: no page was found. Is the index empty?")
        return 1
    baseline_path.write_text(json.dumps(ranks, indent=2) + "\n")
    print(f"Baseline saved to {baseline_path}")
    return 0
