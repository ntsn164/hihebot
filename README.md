# KB Support Assistant & Daily Delta Sync

Automated Zendesk Help Center scraper, Gemini File Search vector store uploader, daily hash-based delta sync job, and lightweight support chat UI.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   # macOS / Linux:      source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.sample` to `.env` and set your Gemini API key:
   ```bash
   cp .env.sample .env
   ```
   Required: `API_KEY=<your_gemini_api_key>` (also accepts `GEMINI_API_KEY`).

## How to Run Locally

- **Verify API key & File Search API:** `python -m src.check_setup`
- **Scrape & delta-sync once (exits 0 on success):** `python main.py`
- **Query the assistant from CLI:** `python -m src.assistant "How do I add a YouTube video?"`
- **Launch the chat web UI (separate from `main.py`):**
  ```bash
  python -m src.web_app
  # Open http://127.0.0.1:8000
  ```
- **Run with Docker (runs once and exits 0):**
  ```bash
  docker build -t kb-sync .
  docker run --rm -e API_KEY="your_gemini_api_key" kb-sync
  ```
- **Run unit tests:** `python -m unittest discover -s tests -v`

## Chunking & Delta Strategy

- **Chunking:** Uses Gemini File Search `white_space_config` with `max_tokens_per_chunk=400` and `max_overlap_tokens=50`. Help Center articles are organized into short task sections; 400 tokens (~300 words) keeps a complete step-by-step section intact while 50 tokens of overlap preserves heading context across chunk boundaries. Because the Gemini File Search API does not return exact chunk counts, chunk totals in logs are estimated locally (`words * 1.3`) and explicitly labeled as estimates.
- **Delta sync:** Each uploaded document stores `article_id` and SHA-256 `content_hash` in Gemini File Search `custom_metadata` so stateless containers do not rely on local state. Modified articles are uploaded first and the old version is deleted only after indexing succeeds.

## Daily Scheduled Job & Logs

- Scheduled daily at `02:00 UTC` via GitHub Actions (`.github/workflows/daily-sync.yml`), which builds and runs the project `Dockerfile` and uploads `sync.log` as an artifact.
- **Job runs & logs:** https://github.com/ntsn164/hihebot/actions
  <!-- Optional: replace with the direct URL of your latest successful workflow run -->

## Assistant Verification Screenshot

Query: *"How do I add a YouTube video?"*

> Note: Google AI Studio's web playground does not expose a direct selector for persistent `FileSearchStore` resources created via the Gemini API, so the screenshot below shows the local FastAPI chat UI backed by the same Gemini File Search store and verbatim system prompt.

![Assistant Screenshot](docs/screenshot.png)
