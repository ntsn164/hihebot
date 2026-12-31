"""Unit tests for scraper cleaning, chunk estimation, citation parsing, and delta sync."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.assistant import extract_article_urls
from src.scraper import (
    ScrapedArticle,
    build_markdown_document,
    clean_html_to_markdown,
    compute_hash,
    extract_slug,
)
from src.sync import sync_articles
from src.vector_store import UploadResult, estimate_chunks


class TestScraper(unittest.TestCase):
    def test_clean_html_preserves_headings_tables_code_and_relative_links(self) -> None:
        html = """
        <nav class="navbar">Site Navigation</nav>
        <div class="ad-slot">Buy now!</div>
        <script>alert('x')</script>
        <h2>Setup Steps</h2>
        <p>Read <a href="/hc/en-us/articles/12345">the guide</a>.</p>
        <table>
          <thead><tr><th>Plan</th><th>Price</th></tr></thead>
          <tbody><tr><td>Standard</td><td>$10</td></tr></tbody>
        </table>
        <pre><code>curl https://example.com/hook</code></pre>
        """
        md = clean_html_to_markdown(html)
        self.assertNotIn("Site Navigation", md)
        self.assertNotIn("Buy now!", md)
        self.assertNotIn("alert('x')", md)
        self.assertIn("## Setup Steps", md)
        self.assertIn("[the guide](/hc/en-us/articles/12345)", md)
        self.assertIn("| Plan | Price |", md)
        self.assertIn("```", md)
        self.assertIn("curl https://example.com/hook", md)

    def test_build_markdown_document_includes_title_and_article_url(self) -> None:
        doc = build_markdown_document(
            title="How to Use YouTube",
            html_url="https://support.optisigns.com/hc/en-us/articles/360051014713",
            body_markdown="Step 1: Open Apps.",
        )
        self.assertTrue(doc.startswith("# How to Use YouTube\n\nArticle URL: https://support.optisigns.com/hc/en-us/articles/360051014713\n"))

    def test_extract_slug_contains_article_id_and_safe_chars(self) -> None:
        article = {
            "id": 360051014713,
            "title": "How to Use YouTube?",
            "html_url": "https://support.optisigns.com/hc/en-us/articles/360051014713-How-to-Use-YouTube",
        }
        self.assertEqual(extract_slug(article), "360051014713-how-to-use-youtube")


class TestChunkingAndCitations(unittest.TestCase):
    def test_estimate_chunks(self) -> None:
        self.assertEqual(estimate_chunks(""), 0)
        self.assertEqual(estimate_chunks("hello world " * 50), 1)
        self.assertGreater(estimate_chunks("word " * 800, max_tokens=400, overlap_tokens=50), 2)

    def test_extract_article_urls_dedupes_and_caps_at_three(self) -> None:
        reply = "\n".join(
            [
                "Answer text.",
                "Article URL: https://support.optisigns.com/hc/en-us/articles/1",
                "Article URL: https://support.optisigns.com/hc/en-us/articles/1",
                "Article URL: https://support.optisigns.com/hc/en-us/articles/2",
                "Article URL: https://support.optisigns.com/hc/en-us/articles/3",
                "Article URL: https://support.optisigns.com/hc/en-us/articles/4",
            ]
        )
        urls = extract_article_urls(reply, limit=3)
        self.assertEqual(
            urls,
            [
                "https://support.optisigns.com/hc/en-us/articles/1",
                "https://support.optisigns.com/hc/en-us/articles/2",
                "https://support.optisigns.com/hc/en-us/articles/3",
            ],
        )


class TestDeltaSync(unittest.TestCase):
    def _make_remote_doc(self, name: str, article_id: str, content_hash: str) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            custom_metadata=[
                SimpleNamespace(key="article_id", string_value=article_id),
                SimpleNamespace(key="content_hash", string_value=content_hash),
            ],
        )

    def _make_article(self, tmpdir: Path, article_id: str, text: str) -> ScrapedArticle:
        path = tmpdir / f"{article_id}-sample.md"
        path.write_text(text, encoding="utf-8")
        return ScrapedArticle(
            article_id=article_id,
            slug=f"{article_id}-sample",
            title=f"Article {article_id}",
            html_url=f"https://support.optisigns.com/hc/en-us/articles/{article_id}",
            updated_at="2026-01-01T00:00:00Z",
            markdown=text,
            content_hash=compute_hash(text),
            file_path=path,
        )

    def test_delta_sync_adds_updates_and_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            a_skip = self._make_article(tmpdir, "1", "unchanged content")
            a_update = self._make_article(tmpdir, "2", "updated content v2")
            a_add = self._make_article(tmpdir, "3", "brand new content")

            remote_docs = [
                self._make_remote_doc("stores/s/documents/doc1", "1", a_skip.content_hash),
                self._make_remote_doc("stores/s/documents/doc2-old", "2", compute_hash("old v1")),
            ]

            call_order: list[str] = []

            def fake_upload(**kwargs) -> UploadResult:
                aid = kwargs["article_id"]
                call_order.append(f"upload:{aid}")
                return UploadResult(
                    file_path=kwargs["file_path"],
                    article_id=aid,
                    document_name=f"stores/s/documents/doc{aid}-new",
                    estimated_chunks=2,
                )

            def fake_delete(client, doc_name: str) -> None:
                call_order.append(f"delete:{doc_name}")

            with (
                patch("src.sync.create_client", return_value=MagicMock()),
                patch("src.sync.get_or_create_store", return_value=SimpleNamespace(name="stores/s", display_name="kb")),
                patch("src.sync.list_store_documents", return_value=remote_docs),
                patch("src.sync.upload_markdown_file", side_effect=fake_upload),
                patch("src.sync.delete_document", side_effect=fake_delete),
            ):
                summary = sync_articles([a_skip, a_update, a_add], workers=1)

            self.assertEqual(summary.added, 1)
            self.assertEqual(summary.updated, 1)
            self.assertEqual(summary.skipped, 1)
            self.assertEqual(summary.failed, 0)
            # Ensure new version is uploaded before old version is deleted.
            self.assertLess(
                call_order.index("upload:2"),
                call_order.index("delete:stores/s/documents/doc2-old"),
            )

    def test_failed_update_does_not_delete_old_document(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            a_update = self._make_article(tmpdir, "2", "updated content v2")
            remote_docs = [
                self._make_remote_doc("stores/s/documents/doc2-old", "2", compute_hash("old v1")),
            ]
            delete_mock = MagicMock()

            with (
                patch("src.sync.create_client", return_value=MagicMock()),
                patch("src.sync.get_or_create_store", return_value=SimpleNamespace(name="stores/s", display_name="kb")),
                patch("src.sync.list_store_documents", return_value=remote_docs),
                patch("src.sync.upload_markdown_file", side_effect=RuntimeError("API error")),
                patch("src.sync.delete_document", delete_mock),
            ):
                with self.assertRaises(RuntimeError):
                    sync_articles([a_update], workers=1)

            delete_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
