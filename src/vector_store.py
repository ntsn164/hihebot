"""Programmatically manage a Gemini File Search store and upload Markdown articles."""

from __future__ import annotations

import argparse
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from google import genai
from google.genai import types

from src.config import (
    get_api_key,
    get_articles_dir,
    get_store_display_name,
    get_store_name,
)
from src.scraper import compute_hash

# Chunking parameters chosen for Help Center articles:
# 400 tokens keeps a typical step-by-step section intact; 50 tokens overlap preserves heading context.
MAX_TOKENS_PER_CHUNK = 400
MAX_OVERLAP_TOKENS = 50

ARTICLE_URL_PATTERN = re.compile(r"^Article URL:\s*(\S+)", re.MULTILINE)


@dataclass
class UploadResult:
    """Result of uploading a single Markdown file to a File Search store."""

    file_path: Path
    article_id: str
    document_name: str
    estimated_chunks: int


def create_client() -> genai.Client:
    """Create an authenticated Gemini API client."""
    return genai.Client(api_key=get_api_key())


def estimate_chunks(
    text: str,
    max_tokens: int = MAX_TOKENS_PER_CHUNK,
    overlap_tokens: int = MAX_OVERLAP_TOKENS,
) -> int:
    """Estimate chunk count locally because the File Search API does not return it."""
    words = len(text.split())
    if words == 0:
        return 0
    approx_tokens = math.ceil(words * 1.3)
    if approx_tokens <= max_tokens:
        return 1
    step = max(1, max_tokens - overlap_tokens)
    return 1 + math.ceil((approx_tokens - max_tokens) / step)


def get_or_create_store(
    client: genai.Client,
    store_name: str | None = None,
    display_name: str | None = None,
) -> types.FileSearchStore:
    """Return an existing File Search store or create a new one."""
    target_name = store_name or get_store_name()
    if target_name:
        return client.file_search_stores.get(name=target_name)

    target_display_name = display_name or get_store_display_name()
    for store in client.file_search_stores.list():
        if store.display_name == target_display_name:
            return store

    return client.file_search_stores.create(
        config={"display_name": target_display_name}
    )


def parse_article_file(file_path: Path) -> tuple[str, str, str, str]:
    """Extract (article_id, article_url, content_hash, text) from a scraped Markdown file."""
    text = file_path.read_text(encoding="utf-8")
    article_id = file_path.stem.split("-", 1)[0]
    url_match = ARTICLE_URL_PATTERN.search(text)
    article_url = url_match.group(1) if url_match else ""
    content_hash = compute_hash(text)
    return article_id, article_url, content_hash, text


def get_document_metadata(doc: types.Document) -> dict[str, str]:
    """Return a flat dict of string custom_metadata fields on a File Search document."""
    result: dict[str, str] = {}
    for item in doc.custom_metadata or []:
        if item.key and item.string_value is not None:
            result[item.key] = item.string_value
    return result


def list_store_documents(client: genai.Client, store_name: str) -> list[types.Document]:
    """List all documents currently stored in a File Search store."""
    return list(client.file_search_stores.documents.list(parent=store_name))


def delete_document(client: genai.Client, document_name: str) -> None:
    """Delete a document and its indexed chunks from a File Search store."""
    client.file_search_stores.documents.delete(
        name=document_name,
        config={"force": True},
    )


def upload_markdown_file(
    client: genai.Client,
    store_name: str,
    file_path: Path,
    article_id: str,
    content_hash: str,
    article_url: str = "",
    poll_interval: float = 2.0,
    max_retries: int = 5,
) -> UploadResult:
    """Upload one Markdown file to the File Search store with chunking and custom metadata."""
    text = file_path.read_text(encoding="utf-8")
    est_chunks = estimate_chunks(text)

    custom_metadata: list[dict[str, str]] = [
        {"key": "article_id", "string_value": article_id},
        {"key": "content_hash", "string_value": content_hash},
    ]
    if article_url:
        custom_metadata.append({"key": "article_url", "string_value": article_url})

    upload_config = {
        "display_name": file_path.name,
        "mime_type": "text/markdown",
        "custom_metadata": custom_metadata,
        "chunking_config": {
            "white_space_config": {
                "max_tokens_per_chunk": MAX_TOKENS_PER_CHUNK,
                "max_overlap_tokens": MAX_OVERLAP_TOKENS,
            }
        },
    }

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            operation = client.file_search_stores.upload_to_file_search_store(
                file=str(file_path),
                file_search_store_name=store_name,
                config=upload_config,
            )
            while not operation.done:
                time.sleep(poll_interval)
                operation = client.operations.get(operation)

            if operation.error:
                raise RuntimeError(f"Indexing failed for {file_path.name}: {operation.error}")

            doc_name = ""
            if operation.response and operation.response.document_name:
                doc_name = operation.response.document_name

            return UploadResult(
                file_path=file_path,
                article_id=article_id,
                document_name=doc_name,
                estimated_chunks=est_chunks,
            )
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                backoff = 5.0 * attempt if "429" in str(exc) else 2.0 * attempt
                time.sleep(backoff)

    raise RuntimeError(f"Failed to upload {file_path.name}: {last_error}") from last_error


def upload_directory(
    articles_dir: Path | None = None,
    limit: int = 0,
    workers: int = 4,
    skip_existing: bool = True,
) -> tuple[str, list[UploadResult]]:
    """Upload Markdown files from a directory into the configured File Search store."""
    source_dir = articles_dir or get_articles_dir()
    files = sorted(source_dir.glob("*.md"))
    if limit > 0:
        files = files[:limit]

    if not files:
        raise FileNotFoundError(f"No .md files found in '{source_dir}'. Run src.scraper first.")

    client = create_client()
    store = get_or_create_store(client)
    print(f"Using File Search store: {store.name} (display_name={store.display_name!r})")

    existing_ids: set[str] = set()
    if skip_existing:
        for doc in list_store_documents(client, store.name):
            aid = get_document_metadata(doc).get("article_id")
            if aid:
                existing_ids.add(aid)

    to_upload: list[Path] = []
    skipped = 0
    for path in files:
        article_id = path.stem.split("-", 1)[0]
        if skip_existing and article_id in existing_ids:
            skipped += 1
        else:
            to_upload.append(path)

    print(
        f"Found {len(files)} files ({skipped} already in store, {len(to_upload)} to upload; "
        f"chunking: max_tokens={MAX_TOKENS_PER_CHUNK}, overlap={MAX_OVERLAP_TOKENS}, workers={workers})..."
    )

    if not to_upload:
        return store.name, []

    results: list[UploadResult] = []
    errors: list[tuple[Path, Exception]] = []

    def _task(path: Path) -> UploadResult:
        article_id, article_url, content_hash, _ = parse_article_file(path)
        return upload_markdown_file(
            client=client,
            store_name=store.name,
            file_path=path,
            article_id=article_id,
            content_hash=content_hash,
            article_url=article_url,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(_task, path): path for path in to_upload}
        for idx, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            try:
                result = future.result()
                results.append(result)
                if idx % 20 == 0 or idx == len(to_upload):
                    print(
                        f"  Progress: {idx}/{len(to_upload)} processed "
                        f"({len(results)} ok, {len(errors)} failed)"
                    )
            except Exception as exc:
                errors.append((path, exc))
                print(f"  [ERROR] {path.name}: {exc}")

    total_estimated_chunks = sum(r.estimated_chunks for r in results)
    print(f"Uploaded files: {len(results)}/{len(to_upload)} (skipped existing: {skipped})")
    print(
        f"Estimated chunks embedded (this run): {total_estimated_chunks} "
        "(estimated locally; Gemini File Search API does not return exact chunk counts)"
    )

    if errors:
        raise RuntimeError(f"{len(errors)} file(s) failed to upload.")

    return store.name, results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Upload scraped Markdown articles to a Gemini File Search store."
    )
    parser.add_argument(
        "--articles-dir",
        type=Path,
        default=get_articles_dir(),
        help="Directory containing scraped .md files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional max number of files to upload (0 = all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent upload workers.",
    )
    args = parser.parse_args()

    upload_directory(
        articles_dir=args.articles_dir,
        limit=args.limit,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
