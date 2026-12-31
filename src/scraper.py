"""Scrape OptiSigns Help Center articles via Zendesk API and convert to clean Markdown."""

from __future__ import annotations

import argparse
import hashlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Tag
from markdownify import markdownify as md
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import ZENDESK_ARTICLES_URL, get_articles_dir, get_max_articles

NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "iframe", "noscript", "form")
NOISE_ATTR_PATTERN = re.compile(
    r"(^|[-_\s])(nav|navbar|sidebar|breadcrumb|advert|ad-slot|ads|banner|promo|cookie|share|social)([-_\s]|$)",
    re.IGNORECASE,
)


@dataclass
class ScrapedArticle:
    """Normalized representation of a scraped Help Center article."""

    article_id: str
    slug: str
    title: str
    html_url: str
    updated_at: str
    markdown: str
    content_hash: str
    file_path: Path


def compute_hash(text: str) -> str:
    """Return SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_slug(article: dict) -> str:
    """Build a filesystem-safe <slug> from the article URL and ID."""
    article_id = str(article["id"])
    html_url = article.get("html_url", "")
    path_tail = urlparse(html_url).path.rstrip("/").split("/")[-1]
    raw_slug = path_tail or f"{article_id}-{article.get('title', 'article')}"
    slug = re.sub(r"[^a-zA-Z0-9-]+", "-", raw_slug).strip("-").lower()
    if not slug.startswith(article_id):
        slug = f"{article_id}-{slug}" if slug else article_id
    return slug[:120].rstrip("-")


def _is_noise_element(tag: Tag) -> bool:
    """Return True if an HTML tag looks like navigation, ad, or non-content chrome."""
    classes = " ".join(tag.get("class") or [])
    element_id = tag.get("id") or ""
    role = tag.get("role") or ""
    if role.lower() in {"navigation", "banner", "complementary", "contentinfo"}:
        return True
    return bool(NOISE_ATTR_PATTERN.search(f"{classes} {element_id}"))


def clean_html_to_markdown(html: str) -> str:
    """Strip navigation/ads from article HTML and convert to clean Markdown."""
    soup = BeautifulSoup(html or "", "html.parser")

    # Remove non-content tags completely.
    for tag in soup.find_all(NOISE_TAGS):
        tag.decompose()

    # Remove elements whose class/id/role indicate nav or ads.
    for tag in list(soup.find_all(True)):
        if tag.attrs and _is_noise_element(tag):
            tag.decompose()

    # Drop empty anchor tags that carry neither text nor an image.
    for anchor in soup.find_all("a"):
        if not anchor.get_text(strip=True) and not anchor.find("img"):
            anchor.decompose()

    # Normalize <pre><code> blocks so markdownify emits clean fenced code blocks.
    for pre in soup.find_all("pre"):
        code_text = pre.get_text()
        pre.clear()
        code_tag = soup.new_tag("code")
        code_tag.string = code_text
        pre.append(code_tag)

    markdown = md(
        str(soup),
        heading_style="ATX",
        bullets="-",
        code_language="",
    )

    # Clean trailing spaces and collapse excessive blank lines.
    lines = [line.rstrip() for line in markdown.replace("\r\n", "\n").split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def build_markdown_document(title: str, html_url: str, body_markdown: str) -> str:
    """Prepend the required title and Article URL header to the Markdown body."""
    safe_title = " ".join(title.split())
    header = f"# {safe_title}\n\nArticle URL: {html_url}\n"
    if body_markdown:
        return f"{header}\n{body_markdown}\n"
    return header


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    max_attempts: int = 4,
) -> dict:
    """Fetch and decode JSON with retries covering mid-stream timeouts and disconnects."""
    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = session.get(url, timeout=(15, 60))
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            if attempt < max_attempts:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last_error}") from last_error


def fetch_articles(max_articles: int = 0, per_page: int = 50) -> list[dict]:
    """Fetch published articles from the paginated Zendesk Help Center API."""
    session = requests.Session()
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"Accept": "application/json", "User-Agent": "kb-sync-bot/1.0"})

    url: str | None = f"{ZENDESK_ARTICLES_URL}?per_page={per_page}"
    articles: list[dict] = []

    while url:
        payload = _get_json_with_retry(session, url)

        for item in payload.get("articles", []):
            if item.get("draft") or not item.get("body"):
                continue
            articles.append(item)
            if max_articles > 0 and len(articles) >= max_articles:
                return articles

        url = payload.get("next_page")

    return articles


def scrape_to_markdown(
    output_dir: Path | None = None,
    max_articles: int = 0,
) -> list[ScrapedArticle]:
    """Scrape articles, write <slug>.md files, and return normalized article records."""
    target_dir = output_dir or get_articles_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_articles = fetch_articles(max_articles=max_articles)
    results: list[ScrapedArticle] = []

    for item in raw_articles:
        article_id = str(item["id"])
        title = item.get("title") or f"Article {article_id}"
        html_url = item.get("html_url", "")
        updated_at = item.get("updated_at", "")
        slug = extract_slug(item)

        body_md = clean_html_to_markdown(item.get("body", ""))
        full_md = build_markdown_document(title, html_url, body_md)
        content_hash = compute_hash(full_md)

        file_path = target_dir / f"{slug}.md"
        file_path.write_text(full_md, encoding="utf-8")

        results.append(
            ScrapedArticle(
                article_id=article_id,
                slug=slug,
                title=title,
                html_url=html_url,
                updated_at=updated_at,
                markdown=full_md,
                content_hash=content_hash,
                file_path=file_path,
            )
        )

    return results


def _find_samples(articles: list[ScrapedArticle]) -> dict[str, list[Path]]:
    """Find sample files containing tables, code blocks, and relative links for inspection."""
    samples: dict[str, list[Path]] = {"table": [], "code": [], "relative_link": [], "youtube": []}
    for art in articles:
        if len(samples["table"]) < 3 and "| ---" in art.markdown:
            samples["table"].append(art.file_path)
        if len(samples["code"]) < 3 and "```" in art.markdown:
            samples["code"].append(art.file_path)
        if len(samples["relative_link"]) < 3 and re.search(r"\]\(/[^)]+\)", art.markdown):
            samples["relative_link"].append(art.file_path)
        if len(samples["youtube"]) < 3 and "youtube" in art.title.lower():
            samples["youtube"].append(art.file_path)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Scrape Help Center articles to Markdown.")
    parser.add_argument(
        "--limit",
        type=int,
        default=get_max_articles(),
        help="Max number of articles to scrape (0 = all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=get_articles_dir(),
        help="Output directory for Markdown files.",
    )
    args = parser.parse_args()

    articles = scrape_to_markdown(output_dir=args.output, max_articles=args.limit)
    print(f"Scraped {len(articles)} articles into '{args.output}'.")

    samples = _find_samples(articles)
    for category, paths in samples.items():
        if paths:
            joined = ", ".join(str(p) for p in paths)
            print(f"  Sample {category}: {joined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
