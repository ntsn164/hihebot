"""Lightweight FastAPI web backend for the OptiBot chat UI (separate from main.py)."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.assistant import ask_optibot

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="OptiBot Mini-Clone")


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def index() -> FileResponse:
    """Serve the single-page OptiBot chat interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> dict:
    """Answer a user question via Gemini File Search; API key stays server-side."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        return ask_optibot(question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run("src.web_app:app", host="127.0.0.1", port=8000, reload=False)
