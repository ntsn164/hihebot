"""Application configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Verbatim system prompt required by the specification.
SYSTEM_PROMPT = """You are OptiBot, the customer-support bot for OptiSigns.com.
• Tone: helpful, factual, concise.
• Only answer using the uploaded docs.
• Max 5 bullet points; else link to the doc.
• Cite up to 3 "Article URL:" lines per reply."""

ZENDESK_ARTICLES_URL = (
    "https://support.optisigns.com/api/v2/help_center/en-us/articles.json"
)
BASE_SUPPORT_URL = "https://support.optisigns.com"

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_STORE_DISPLAY_NAME = "kb-support-store"
DEFAULT_ARTICLES_DIR = Path("articles")


def get_api_key() -> str:
    """Return the Gemini API key from API_KEY or GEMINI_API_KEY."""
    api_key = os.getenv("API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing Gemini API key. Set API_KEY or GEMINI_API_KEY in .env or environment."
        )
    return api_key.strip()


def get_model_name() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()


def get_store_name() -> str | None:
    """Return the explicit File Search store resource name, if configured."""
    value = os.getenv("FILE_SEARCH_STORE_NAME", "").strip()
    return value or None


def get_store_display_name() -> str:
    """Return the display name used when creating or looking up the File Search store."""
    return os.getenv("FILE_SEARCH_STORE_DISPLAY_NAME", DEFAULT_STORE_DISPLAY_NAME).strip()


def get_articles_dir() -> Path:
    """Return the local directory where scraped Markdown files are stored."""
    return Path(os.getenv("ARTICLES_DIR", str(DEFAULT_ARTICLES_DIR)))


def get_max_articles() -> int:
    """Return max articles to scrape (0 means no limit)."""
    raw = os.getenv("MAX_ARTICLES", "0").strip()
    return int(raw) if raw.isdigit() else 0
