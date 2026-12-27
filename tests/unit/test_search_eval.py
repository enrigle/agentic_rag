"""Unit tests for the search-only eval (no LLM calls)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_rag.evaluation.search_eval import (
    SearchItem,
    compare_ranks,
    load_items,
    page_rank,
    run_search_eval,
    summarize,
)
from agentic_rag.models import SearchResult


def _sr(title: str) -> SearchResult:
    return SearchResult(title, title, f"u/{title}", "body", 1.0)


class FakeSearcher:
    def __init__(self, pages: dict[str, list[str]]) -> None:
        self._pages = pages
        self.calls: list[tuple[str, str | None]] = []

    async def search_notes(
        self, query: str, translated_query: str | None = None
    ) -> list[SearchResult]:
        self.calls.append((query, translated_query))
        return [_sr(t) for t in self._pages[query]]


def test_page_rank_is_best_rank_of_any_expected_page() -> None:
    results = [_sr("A"), _sr("B "), _sr("C")]
    assert page_rank(results, ["C", "B"]) == 2  # titles compared without outer spaces
    assert page_rank(results, ["Z"]) is None
    assert page_rank([], ["A"]) is None


def test_page_rank_needs_expected_text_in_the_page() -> None:
    # The right page with the wrong chunks cannot answer the question.
    results = [_sr("A"), _sr("B")]
    assert page_rank(results, ["A"], "BODY") == 1  # case ignored
    assert page_rank(results, ["A"], "5-15m") is None


def test_summarize_counts_misses_as_zero() -> None:
    s = summarize({"a": 1, "b": 2, "c": None, "d": 1})
    assert (s.total, s.first, s.found) == (4, 2, 3)
    assert s.mrr == pytest.approx(2.5 / 4)


def test_compare_ranks_splits_worse_and_better() -> None:
    old = {"same": 1, "worse": 1, "lost": 3, "better": 4, "found": None, "still": None}
    new = {"same": 1, "worse": 2, "lost": None, "better": 1, "found": 5, "still": None}
    worse, better = compare_ranks(old, {**new, "new": 5})
    assert worse == ["worse: 1 -> 2", "lost: 3 -> not found"]
    assert better == ["better: 4 -> 1", "found: not found -> 5"]


def test_compare_ranks_flags_question_missing_from_new_run() -> None:
    # A renamed or deleted question must not drop out of the check silently.
    worse, _ = compare_ranks({"gone": 1, "gone-miss": None}, {})
    assert worse == ["gone: question removed", "gone-miss: question removed"]


def test_load_items_rejects_bad_entries(tmp_path: Path) -> None:
    path = tmp_path / "search.json"
    good = {"id": "a", "query": "q", "expected_pages": ["P"]}
    path.write_text(json.dumps([good]))
    assert load_items(path) == [SearchItem("a", "q", ["P"])]
    for bad in (
        [{**good, "expected_pages": []}],
        [{**good, "query": ""}],
        [{**good, "translated_query": 3}],
        [{**good, "expected_text": 3}],
        [{**good, "expected_text": ""}],
        [good, good],
        [],
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            load_items(path)


async def test_run_saves_baseline_then_fails_on_regression(tmp_path: Path) -> None:
    items = tmp_path / "search.json"
    baseline = tmp_path / "baseline.json"
    items.write_text(
        json.dumps(
            [
                {
                    "id": "a",
                    "query": "q",
                    "translated_query": "tq",
                    "expected_pages": ["P"],
                }
            ]
        )
    )
    good, bad = FakeSearcher({"q": ["P"]}), FakeSearcher({"q": ["X", "P"]})

    assert await run_search_eval(good, items, baseline, save=True) == 0
    assert good.calls == [("q", "tq")]
    assert json.loads(baseline.read_text()) == {"a": 1}
    assert await run_search_eval(good, items, baseline) == 0
    assert await run_search_eval(bad, items, baseline) == 1
    assert json.loads(baseline.read_text()) == {"a": 1}  # only --save writes


def _write_item(path: Path) -> None:
    path.write_text(json.dumps([{"id": "a", "query": "q", "expected_pages": ["P"]}]))


@pytest.mark.parametrize(
    ("before", "pages", "code", "text"),
    [
        (2, ["P"], 0, "BETTER"),
        (1, ["P"], 0, "NO CHANGE"),
        (1, ["X", "P"], 1, "WORSE"),
    ],
)
async def test_run_prints_verdict(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    before: int,
    pages: list[str],
    code: int,
    text: str,
) -> None:
    items, baseline = tmp_path / "search.json", tmp_path / "baseline.json"
    _write_item(items)
    baseline.write_text(json.dumps({"a": before}))
    assert await run_search_eval(FakeSearcher({"q": pages}), items, baseline) == code
    assert f"Verdict: {text}" in capsys.readouterr().out


async def test_save_shows_regressions_and_refuses_empty_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    items, baseline = tmp_path / "search.json", tmp_path / "baseline.json"
    _write_item(items)
    baseline.write_text(json.dumps({"a": 1}))

    lost = FakeSearcher({"q": []})  # e.g. an empty index: would disable the check
    assert await run_search_eval(lost, items, baseline, save=True) == 1
    assert json.loads(baseline.read_text()) == {"a": 1}

    lower = FakeSearcher({"q": ["X", "P"]})
    assert await run_search_eval(lower, items, baseline, save=True) == 0
    assert "WORSE a: 1 -> 2" in capsys.readouterr().out
    assert json.loads(baseline.read_text()) == {"a": 2}
