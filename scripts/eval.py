"""Interactive evaluation CLI.

Usage:
    uv run python scripts/eval.py           # rate answers to evals/queries.json
    uv run python scripts/eval.py --report  # summary from evals/results.jsonl
    uv run python scripts/eval.py --auto    # automated checks; exit 0 only if all pass
    uv run python scripts/eval.py --search  # page ranks, no LLM; exit 1 if worse than baseline

Thin wrapper around Evaluator so ratings, result storage, and Langfuse scoring
share one implementation with the library pipeline.
"""

import argparse
import asyncio
import logging
import sys

from dotenv import load_dotenv

load_dotenv()  # loads .env from cwd (or any parent dir)

from agentic_rag.evaluation.evaluator import EVALS_DIR, Evaluator
from agentic_rag.evaluation.search_eval import run_search_eval
from agentic_rag.pipeline.rag_pipeline import create_pipeline


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Eval the agentic RAG system")
    parser.add_argument(
        "--report", action="store_true", help="Print summary from saved results"
    )
    parser.add_argument(
        "--auto", action="store_true", help="Run automated checks; exit 1 on any fail"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=60.0,
        help="Seconds to sleep between items with --auto (rate limits)",
    )
    parser.add_argument(
        "--search", action="store_true", help="Check page ranks only, without an LLM"
    )
    parser.add_argument(
        "--save", action="store_true", help="With --search: store ranks as baseline"
    )
    args = parser.parse_args()
    if args.save and not args.search:
        parser.error("--save needs --search")

    if args.search:
        sys.exit(
            asyncio.run(
                run_search_eval(
                    create_pipeline(use_cache=False),
                    EVALS_DIR / "search.json",
                    EVALS_DIR / "search_baseline.json",
                    save=args.save,
                )
            )
        )

    evaluator = Evaluator()
    if args.auto:
        sys.exit(asyncio.run(evaluator.run_auto(args.delay)))
    elif args.report:
        evaluator.report()
    else:
        asyncio.run(evaluator.run())
