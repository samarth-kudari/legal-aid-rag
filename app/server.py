"""
app/server.py - FastAPI Backend for NyayaSahay Legal-Aid RAG Assistant
Serves the modern web UI and provides /api/chat, /api/transcribe, /api/acts, and session endpoints.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
STATIC_DIR = APP_DIR / "static"
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(dotenv_path=ENV_PATH)

if str(APP_DIR) not in sys.path:
    sys.path.append(str(APP_DIR))

from document_processor import SUPPORTED_EXTENSIONS, SessionDocumentStore
from generator import (
    SUPPORTED_LANGUAGES,
    LegalAnswerGenerator,
    get_gemini_api_key,
    normalize_language,
)
from retriever import LegalRetriever

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per file
GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"

ACT_NAME_MAP = {
    "A2019-35.pdf": "Consumer Protection Act, 2019",
    "A2005-22.pdf": "Right to Information Act, 2005 (RTI)",
    "A2000-34.pdf": "Chemical Weapons Convention Act, 2000",
    "2019-32.pdf": "Protection of Human Rights (Amendment) Act, 2019",
    "2009-10.pdf": "Central Universities Act, 2009",
    "2023-18.pdf": "Jan Vishwas (Provisions Amendment) Act, 2023",
    "2023-18 (1).pdf": "Jan Vishwas (Provisions Amendment) Act, 2023",
}


def get_act_title(filename: str) -> str:
    return ACT_NAME_MAP.get(filename, filename.replace(".pdf", ""))


def get_groq_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your-key-here":
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY is missing in .env. Please add GROQ_API_KEY to enable voice transcription.",
        )
    return api_key.strip().strip('"').strip("'")


class AppState:
    retriever: LegalRetriever | None = None
    generator: LegalAnswerGenerator | None = None
    doc_store: SessionDocumentStore = SessionDocumentStore()


state = AppState()


def ensure_pipeline() -> tuple[LegalRetriever, LegalAnswerGenerator]:
    if state.retriever is None:
        state.retriever = LegalRetriever()
    if state.generator is None:
        state.generator = LegalAnswerGenerator()
    return state.retriever, state.generator


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        ensure_pipeline()
    except Exception as exc:
        print(f"Warning: Lazy initialization deferred due to startup error: {exc}")
    yield


app = FastAPI(title="NyayaSahay Legal-Aid RAG API", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    has_gemini = False
    try:
        get_gemini_api_key()
        has_gemini = True
    except Exception:
        has_gemini = False

    has_groq = bool((os.getenv("GROQ_API_KEY") or "").strip())
    return {
        "status": "ok",
        "gemini_configured": has_gemini,
        "groq_configured": has_groq,
        "languages": list(SUPPORTED_LANGUAGES.keys()),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.get("/api/acts")
async def list_acts() -> dict[str, Any]:
    pdf_dir = PROJECT_ROOT / "data" / "pdfs"
    acts = []
    if pdf_dir.exists():
        for pdf in sorted(pdf_dir.glob("*.pdf")):
            acts.append({
                "filename": pdf.name,
                "title": get_act_title(pdf.name),
            })
    return {"acts": acts}


@app.post("/api/chat")
async def chat_endpoint(
    message: str = Form(""),
    language: str = Form("English"),
    top_k: int = Form(3),
    session_id: str = Form("default"),
    files: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    user_query = (message or "").strip()
    if not user_query and not files:
        raise HTTPException(status_code=400, detail="Please enter a legal question or attach a document.")

    if not user_query and files:
        user_query = "Please analyze the uploaded legal document(s) and summarize the key legal obligations, rights, and issues."

    top_k = max(1, min(int(top_k), 8))
    lang = normalize_language(language)

    try:
        retriever, generator = ensure_pipeline()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RAG initialization error: {exc}") from exc

    uploaded_in_turn: list[dict[str, Any]] = []
    if files:
        raw_files: list[tuple[str, bytes]] = []
        for upload in files:
            filename = upload.filename or "document"
            ext = Path(filename).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file '{filename}'. Allowed formats: .pdf, .docx, .txt, .png, .jpg",
                )
            content = await upload.read()
            if len(content) > MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"File '{filename}' exceeds the 15 MB size limit.",
                )
            if not content:
                raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")
            raw_files.append((filename, content))

        try:
            process_result = state.doc_store.add_files(session_id, raw_files, retriever.model)
            uploaded_in_turn = process_result["added"]
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to process uploaded file: {exc}") from exc

    # Translate non-English query to English internally for accurate vector search
    english_query = generator.translate_to_english(user_query, source_language=lang)

    # Retrieve from main Qdrant statutory knowledge base & session uploaded documents
    retrieved_chunks = retriever.retrieve(english_query, top_k=top_k)
    uploaded_chunks = state.doc_store.retrieve(session_id, english_query, retriever.model, top_k=4)
    session_images = state.doc_store.get_images(session_id)

    try:
        result = generator.generate_answer(
            question=user_query,
            retrieved_chunks=retrieved_chunks,
            language=lang,
            uploaded_chunks=uploaded_chunks,
            images=session_images,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation error: {exc}") from exc

    enriched_sources = []
    for src in result.get("sources", []):
        filename = src.get("source", "Unknown")
        enriched_sources.append({
            "source": filename,
            "title": filename if src.get("is_uploaded") else get_act_title(filename),
            "page": src.get("page", "?"),
            "score": src.get("score", 0.0),
            "text": src.get("text", ""),
            "is_uploaded": bool(src.get("is_uploaded", False)),
        })

    return {
        "answer": result["answer"],
        "language": lang,
        "english_query": english_query,
        "sources": enriched_sources,
        "uploaded_in_turn": uploaded_in_turn,
        "session_files": state.doc_store.get_files(session_id),
    }


@app.post("/api/session/clear")
async def clear_session(session_id: str = Form("default")) -> dict[str, str]:
    state.doc_store.clear_session(session_id)
    return {"status": "cleared", "session_id": session_id}


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form("English"),
) -> dict[str, Any]:
    groq_api_key = get_groq_api_key()
    audio_bytes = await file.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Recorded audio file is empty.")

    lang = normalize_language(language)
    lang_code = SUPPORTED_LANGUAGES.get(lang, "en")

    filename = file.filename or "recording.webm"
    content_type = file.content_type or "audio/webm"

    try:
        response = requests.post(
            GROQ_TRANSCRIPTION_URL,
            headers={"Authorization": f"Bearer {groq_api_key}"},
            files={"file": (filename, audio_bytes, content_type)},
            data={
                "model": "whisper-large-v3",
                "language": lang_code,
                "response_format": "json",
            },
            timeout=45,
        )
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Failed to reach Groq Whisper API: {exc}") from exc

    if response.status_code != 200:
        raise HTTPException(
            status_code=502,
            detail=f"Groq transcription failed (HTTP {response.status_code}): {response.text}",
        )

    data = response.json()
    transcript = (data.get("text") or "").strip()
    return {
        "text": transcript,
        "language": lang,
        "language_code": lang_code,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=True)
