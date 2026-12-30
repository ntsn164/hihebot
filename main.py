"""Daily scrape-and-delta-sync job entrypoint. Runs once and exits 0 on success."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from src.config import get_articles_dir, get_max_articles
from src.scraper import scrape_to_markdown
from src.sync import sync_articles


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Scrape OptiSigns Help Center articles and sync deltas to Gemini File Search."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=get_max_articles(),
        help="Optional max number of articles to scrape (0 = all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent upload workers.",
    )
    args = parser.parse_args()

    started_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{started_at}] Starting daily scrape-and-sync job...")

    try:
        articles = scrape_to_markdown(
            output_dir=get_articles_dir(),
            max_articles=args.limit,
        )
        print(f"Scraped {len(articles)} articles.")
        sync_articles(articles, workers=args.workers)
    except Exception as exc:
        print(f"[ERROR] Daily job failed: {exc}", file=sys.stderr)
        return 1

    finished_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{finished_at}] Daily job finished successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
