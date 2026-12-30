"""Delta synchronization between scraped Markdown articles and the Gemini File Search store."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from google.genai import types

from src.scraper import ScrapedArticle
from src.vector_store import (
    create_client,
    delete_document,
    get_document_metadata,
    get_or_create_store,
    list_store_documents,
    upload_markdown_file,
)


@dataclass
class SyncSummary:
    """Counts and metadata from a delta sync run."""

    store_name: str
    total_scraped: int
    added: int = 0
    updated: int = 0
    skipped: int = 0
    failed: int = 0
    estimated_chunks_embedded: int = 0


def _index_store_documents(
    documents: list[types.Document],
) -> dict[str, list[tuple[str, str]]]:
    """Map article_id -> list of (document_name, content_hash) from store metadata."""
    by_article: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for doc in documents:
        if not doc.name:
            continue
        meta = get_document_metadata(doc)
        article_id = meta.get("article_id")
        content_hash = meta.get("content_hash", "")
        if article_id:
            by_article[article_id].append((doc.name, content_hash))
    return by_article


def sync_articles(
    articles: list[ScrapedArticle],
    workers: int = 4,
) -> SyncSummary:
    """Upload only new or modified articles, deleting old versions only after new upload succeeds."""
    client = create_client()
    store = get_or_create_store(client)
    print(f"Syncing against File Search store: {store.name} (display_name={store.display_name!r})")

    existing_docs = list_store_documents(client, store.name)
    remote_index = _index_store_documents(existing_docs)
    print(f"Remote store documents: {len(existing_docs)} ({len(remote_index)} unique articles)")

    summary = SyncSummary(store_name=store.name, total_scraped=len(articles))

    to_add: list[ScrapedArticle] = []
    to_update: list[tuple[ScrapedArticle, list[str]]] = []

    for article in articles:
        remote_entries = remote_index.get(article.article_id, [])
        if not remote_entries:
            to_add.append(article)
            continue

        matching = [doc_name for doc_name, h in remote_entries if h == article.content_hash]
        stale = [doc_name for doc_name, h in remote_entries if h != article.content_hash]

        if matching:
            summary.skipped += 1
            # Clean up any leftover stale duplicates for this article_id.
            for stale_doc in stale:
                delete_document(client, stale_doc)
        else:
            old_doc_names = [doc_name for doc_name, _ in remote_entries]
            to_update.append((article, old_doc_names))

    print(
        f"Delta plan: {len(to_add)} to add, {len(to_update)} to update, "
        f"{summary.skipped} skipped"
    )

    def _handle_add(article: ScrapedArticle) -> tuple[str, int]:
        result = upload_markdown_file(
            client=client,
            store_name=store.name,
            file_path=article.file_path,
            article_id=article.article_id,
            content_hash=article.content_hash,
            article_url=article.html_url,
        )
        return "added", result.estimated_chunks

    def _handle_update(
        article: ScrapedArticle,
        old_doc_names: list[str],
    ) -> tuple[str, int]:
        # Upload the new version first so a failed upload never leaves the store missing data.
        result = upload_markdown_file(
            client=client,
            store_name=store.name,
            file_path=article.file_path,
            article_id=article.article_id,
            content_hash=article.content_hash,
            article_url=article.html_url,
        )
        for old_name in old_doc_names:
            if old_name != result.document_name:
                delete_document(client, old_name)
        return "updated", result.estimated_chunks

    if to_add or to_update:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            futures = {}
            for article in to_add:
                futures[executor.submit(_handle_add, article)] = article.slug
            for article, old_names in to_update:
                futures[executor.submit(_handle_update, article, old_names)] = article.slug

            for future in as_completed(futures):
                slug = futures[future]
                try:
                    action, est_chunks = future.result()
                    if action == "added":
                        summary.added += 1
                    else:
                        summary.updated += 1
                    summary.estimated_chunks_embedded += est_chunks
                except Exception as exc:
                    summary.failed += 1
                    print(f"  [ERROR] {slug}: {exc}")

    print(
        f"Sync complete: added={summary.added}, updated={summary.updated}, "
        f"skipped={summary.skipped}, failed={summary.failed}"
    )
    print(
        f"Estimated chunks embedded (this run): {summary.estimated_chunks_embedded} "
        "(estimated locally; Gemini File Search API does not return exact chunk counts)"
    )

    if summary.failed > 0:
        raise RuntimeError(f"Delta sync finished with {summary.failed} failed article(s).")

    return summary
