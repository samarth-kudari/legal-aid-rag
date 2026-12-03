"""
app/document_processor.py - Uploaded Document Parsing & Per-Session Vector Store
"""

from __future__ import annotations

import base64
import io
import threading
from pathlib import Path
from typing import Any

import docx
import fitz  # PyMuPDF fallback for scanned/complex PDFs
import numpy as np
from PIL import Image
from pypdf import PdfReader

SUPPORTED_TEXT_EXTENSIONS = {".pdf", ".docx", ".txt"}
SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS

IMAGE_MIME_MAP = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def chunk_text(text: str, source: str, page: int | str = 1, chunk_size: int = 600, chunk_overlap: int = 100) -> list[dict[str, Any]]:
    """Splits cleaned text into overlapping chunks preserving source and page metadata."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [{"text": cleaned, "source": source, "page": page}]

    chunks: list[dict[str, Any]] = []
    start = 0
    step = max(1, chunk_size - chunk_overlap)
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append({
            "text": cleaned[start:end],
            "source": source,
            "page": page,
        })
        if end >= len(cleaned):
            break
        start += step
    return chunks


def extract_pdf_pages(file_bytes: bytes, filename: str) -> list[dict[str, Any]]:
    """Extracts text page-by-page from a PDF using pypdf with PyMuPDF fallback."""
    pages: list[dict[str, Any]] = []
    reader = PdfReader(io.BytesIO(file_bytes))
    fitz_doc = None

    try:
        for idx, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                if fitz_doc is None:
                    fitz_doc = fitz.open(stream=file_bytes, filetype="pdf")
                if idx < len(fitz_doc):
                    text = fitz_doc[idx].get_text("text").strip()
            if text:
                pages.append({"page": idx + 1, "text": text})
    finally:
        if fitz_doc is not None:
            fitz_doc.close()

    return pages


def extract_docx_text(file_bytes: bytes) -> str:
    """Extracts paragraphs and table text from a .docx file."""
    document = docx.Document(io.BytesIO(file_bytes))
    parts: list[str] = []

    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in document.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                parts.append(" | ".join(row_cells))

    return "\n".join(parts)


def decode_text_bytes(file_bytes: bytes) -> str:
    """Decodes plain text bytes trying UTF-8 first with common fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def prepare_image_payload(file_bytes: bytes, filename: str, ext: str) -> dict[str, Any]:
    """Validates an image file and encodes it as base64 for Gemini multimodal input."""
    with Image.open(io.BytesIO(file_bytes)) as img:
        img.verify()

    mime_type = IMAGE_MIME_MAP.get(ext, "image/jpeg")
    return {
        "filename": filename,
        "mime_type": mime_type,
        "data_b64": base64.b64encode(file_bytes).decode("ascii"),
    }


def process_uploaded_file(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """
    Processes a single uploaded file into either text chunks or a multimodal image payload.
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for '{filename}'. "
            f"Allowed types: .pdf, .docx, .txt, .png, .jpg"
        )

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        image_payload = prepare_image_payload(file_bytes, filename, ext)
        return {
            "kind": "image",
            "filename": filename,
            "image": image_payload,
            "chunks": [],
        }

    chunks: list[dict[str, Any]] = []
    if ext == ".pdf":
        pages = extract_pdf_pages(file_bytes, filename)
        for p in pages:
            chunks.extend(chunk_text(p["text"], source=filename, page=p["page"]))
    elif ext == ".docx":
        text = extract_docx_text(file_bytes)
        chunks.extend(chunk_text(text, source=filename, page=1))
    elif ext == ".txt":
        text = decode_text_bytes(file_bytes)
        chunks.extend(chunk_text(text, source=filename, page=1))

    return {
        "kind": "document",
        "filename": filename,
        "image": None,
        "chunks": chunks,
    }


class SessionDocumentStore:
    """
    Thread-safe, per-session temporary vector store for user-uploaded legal documents
    and multimodal image attachments.
    """

    def __init__(self, max_session_images: int = 4):
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._max_session_images = max_session_images

    def _get_or_create_session(self, session_id: str) -> dict[str, Any]:
        if session_id not in self._sessions:
            self._sessions[session_id] = {
                "chunks": [],
                "vectors": None,
                "images": [],
                "files": [],
            }
        return self._sessions[session_id]

    def add_files(self, session_id: str, files: list[tuple[str, bytes]], embed_model: Any) -> dict[str, Any]:
        """Processes and indexes uploaded files into the given session's temporary store."""
        processed_summary: list[dict[str, Any]] = []
        new_chunks: list[dict[str, Any]] = []
        new_images: list[dict[str, Any]] = []

        for filename, file_bytes in files:
            result = process_uploaded_file(filename, file_bytes)
            if result["kind"] == "image":
                new_images.append(result["image"])
                processed_summary.append({
                    "filename": filename,
                    "kind": "image",
                    "chunks": 0,
                })
            else:
                file_chunks = result["chunks"]
                if not file_chunks:
                    raise ValueError(
                        f"Could not extract readable text from '{filename}'. "
                        "If it is a scanned PDF, try uploading a page image (.png/.jpg)."
                    )
                new_chunks.extend(file_chunks)
                processed_summary.append({
                    "filename": filename,
                    "kind": "document",
                    "chunks": len(file_chunks),
                })

        new_vectors = None
        if new_chunks:
            texts = [c["text"] for c in new_chunks]
            encoded = embed_model.encode(texts, normalize_embeddings=True)
            new_vectors = np.asarray(encoded, dtype=np.float32)

        with self._lock:
            session = self._get_or_create_session(session_id)
            if new_chunks and new_vectors is not None:
                session["chunks"].extend(new_chunks)
                if session["vectors"] is None:
                    session["vectors"] = new_vectors
                else:
                    session["vectors"] = np.vstack([session["vectors"], new_vectors])

            if new_images:
                session["images"].extend(new_images)
                session["images"] = session["images"][-self._max_session_images:]

            session["files"].extend(processed_summary)

        return {
            "added": processed_summary,
            "new_images": new_images,
        }

    def retrieve(self, session_id: str, query: str, embed_model: Any, top_k: int = 4) -> list[dict[str, Any]]:
        """Retrieves the most relevant uploaded document chunks for the session."""
        with self._lock:
            session = self._sessions.get(session_id)
            if not session or not session["chunks"] or session["vectors"] is None:
                return []
            chunks = list(session["chunks"])
            vectors = session["vectors"]

        if len(chunks) <= top_k:
            return [
                {
                    "text": c["text"],
                    "source": c["source"],
                    "page": c["page"],
                    "score": 1.0,
                    "is_uploaded": True,
                }
                for c in chunks
            ]

        query_vec = np.asarray(embed_model.encode(query, normalize_embeddings=True), dtype=np.float32)
        scores = vectors @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_indices:
            chunk = chunks[int(idx)]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "page": chunk["page"],
                "score": round(float(scores[int(idx)]), 4),
                "is_uploaded": True,
            })
        return results

    def get_images(self, session_id: str) -> list[dict[str, Any]]:
        """Returns active multimodal images stored for the session."""
        with self._lock:
            session = self._sessions.get(session_id)
            return list(session["images"]) if session else []

    def get_files(self, session_id: str) -> list[dict[str, Any]]:
        """Returns metadata for files uploaded in the session."""
        with self._lock:
            session = self._sessions.get(session_id)
            return list(session["files"]) if session else []

    def clear_session(self, session_id: str) -> None:
        """Clears all temporary documents and images for the session."""
        with self._lock:
            self._sessions.pop(session_id, None)
