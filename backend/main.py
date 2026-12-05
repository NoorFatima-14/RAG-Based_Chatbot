
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import rag_engine

log = logging.getLogger("docchat")


MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "3600"))
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "20"))
UPLOADS_PER_MINUTE = int(os.getenv("UPLOADS_PER_MINUTE", "5"))
QUESTIONS_PER_MINUTE = int(os.getenv("QUESTIONS_PER_MINUTE", "10"))

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="DocChat API")

_sessions: dict[str, dict] = {}
_lock = threading.Lock()


def _cleanup_sessions() -> None:
    """Remove old sessions; if still too many, remove the oldest ones."""
    now = time.time()
    with _lock:
        for sid in [s for s, v in _sessions.items() if now - v["last_used"] > SESSION_TTL_SECONDS]:
            del _sessions[sid]
        while len(_sessions) >= MAX_SESSIONS:
            oldest = min(_sessions, key=lambda s: _sessions[s]["last_used"])
            del _sessions[oldest]


_hits: dict[str, deque] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit(request: Request, action: str, limit: int) -> None:
    key = f"{action}:{_client_ip(request)}"
    now = time.time()
    with _lock:
        hits = _hits[key]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= limit:
            raise HTTPException(429, "Too many requests. Please wait a minute and try again.")
        hits.append(now)


# ---- API ----
class AskBody(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=1000)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "provider": rag_engine.LLM_PROVIDER,
        "api_key_set": bool(os.getenv(rag_engine.key_env_name())),
        "model": rag_engine.model_name(),
    }


@app.post("/api/upload")
def upload(request: Request, file: UploadFile = File(...)):
    _rate_limit(request, "upload", UPLOADS_PER_MINUTE)

    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")

    data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is too large. Maximum size is {MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(400, "This file is not a valid PDF.")

    try:
        chunks = rag_engine.load_and_split_pdf(data)
    except Exception:
        log.exception("Could not read PDF")
        raise HTTPException(400, "Could not read this PDF. It may be damaged or password protected.")
    if not chunks:
        raise HTTPException(
            422, "No text found in this PDF. It may be a scanned document (images only)."
        )

    store = rag_engine.create_vector_store(chunks)

    _cleanup_sessions()
    session_id = uuid.uuid4().hex
    with _lock:
        _sessions[session_id] = {"store": store, "last_used": time.time()}

    return {"session_id": session_id, "filename": file.filename, "chunks": len(chunks)}


@app.post("/api/ask")
def ask(request: Request, body: AskBody):
    _rate_limit(request, "ask", QUESTIONS_PER_MINUTE)

    with _lock:
        session = _sessions.get(body.session_id)
        if session:
            session["last_used"] = time.time()
    if not session:
        raise HTTPException(404, "Session expired. Please upload your PDF again.")

    try:
        answer, docs = rag_engine.answer_question(session["store"], body.question.strip())
    except RuntimeError as e:
        log.error("Config error: %s", e)
        raise HTTPException(500, f"Server setup problem: {e}")
    except Exception as e:
        log.exception("LLM call failed")
        text = str(e).lower()
        if "429" in text or "rate limit" in text or "resource_exhausted" in text:
            raise HTTPException(429, "The AI service quota or rate limit was reached. Please wait a minute and try again.")
        if "401" in text or "invalid api key" in text or "api key not valid" in text:
            raise HTTPException(502, "The AI service rejected the API key. Check the key on the server.")
        if "decommissioned" in text or "not_found" in text or "not found" in text or "404" in text:
            raise HTTPException(
                502,
                "The AI model name was not found or is retired. Set a valid GROQ_MODEL (or GEMINI_MODEL) on the server.",
            )
        raise HTTPException(502, "The AI service returned an error. Please try again.")

    sources = [
        {
            "page": int(d.metadata.get("page", 0)) + 1,
            "text": d.page_content[:200].strip(),
        }
        for d in docs
    ]
    return {"answer": answer, "sources": sources}



app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
