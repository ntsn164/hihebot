"""Query Gemini with the verbatim OptiBot system prompt and File Search store."""

from __future__ import annotations

import argparse
import re

from google.genai import types

from src.config import SYSTEM_PROMPT, get_model_name
from src.vector_store import create_client, get_or_create_store

ARTICLE_URL_LINE_RE = re.compile(r"Article URL:\s*(https?://[^\s\)\]>]+)", re.IGNORECASE)
SUPPORT_ARTICLE_URL_RE = re.compile(
    r"https?://support\.optisigns\.com/hc/[^\s\)\]>\"']+", re.IGNORECASE
)

_cached_store_name: str | None = None


def resolve_store_name(store_name: str | None = None) -> str:
    """Resolve and cache the File Search store resource name."""
    global _cached_store_name
    if store_name:
        return store_name
    if _cached_store_name:
        return _cached_store_name
    client = create_client()
    store = get_or_create_store(client)
    _cached_store_name = store.name
    return _cached_store_name


def extract_article_urls(
    text: str,
    response: types.GenerateContentResponse | None = None,
    limit: int = 3,
) -> list[str]:
    """Extract up to `limit` unique cited Article URLs from reply text or grounding metadata."""
    urls: list[str] = []

    def _add(raw_url: str) -> None:
        cleaned = raw_url.rstrip(".,;:)")
        if cleaned and cleaned not in urls and len(urls) < limit:
            urls.append(cleaned)

    for match in ARTICLE_URL_LINE_RE.finditer(text):
        _add(match.group(1))

    if len(urls) < limit:
        for match in SUPPORT_ARTICLE_URL_RE.finditer(text):
            _add(match.group(0))

    if len(urls) < limit and response and response.candidates:
        metadata = response.candidates[0].grounding_metadata
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            ctx = getattr(chunk, "retrieved_context", None)
            ctx_text = getattr(ctx, "text", None) or ""
            for match in ARTICLE_URL_LINE_RE.finditer(ctx_text):
                _add(match.group(1))
            if len(urls) >= limit:
                break

    return urls


def ask_optibot(question: str, store_name: str | None = None) -> dict:
    """Send a question to Gemini grounded in the File Search store."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    client = create_client()
    resolved_store = resolve_store_name(store_name)
    model = get_model_name()

    response = client.models.generate_content(
        model=model,
        contents=cleaned_question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=[
                types.Tool(
                    file_search=types.FileSearch(
                        file_search_store_names=[resolved_store]
                    )
                )
            ],
            temperature=0.2,
        ),
    )

    answer = (response.text or "").strip()
    urls = extract_article_urls(answer, response=response, limit=3)

    # Guarantee explicit "Article URL:" citation lines if the model formatted links inline.
    if urls and not ARTICLE_URL_LINE_RE.search(answer):
        citation_block = "\n".join(f"Article URL: {url}" for url in urls)
        answer = f"{answer}\n\n{citation_block}" if answer else citation_block

    return {
        "question": cleaned_question,
        "answer": answer,
        "urls": urls,
        "model": model,
        "store": resolved_store,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask OptiBot a question via Gemini File Search.")
    parser.add_argument(
        "question",
        nargs="?",
        default="How do I add a YouTube video?",
        help="Question to ask OptiBot.",
    )
    args = parser.parse_args()

    result = ask_optibot(args.question)
    print(f"Model: {result['model']}")
    print(f"Store: {result['store']}")
    print(f"Question: {result['question']}\n")
    print(result["answer"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
