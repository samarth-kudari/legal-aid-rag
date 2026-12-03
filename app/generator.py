"""
app/generator.py - Answer Generation & Multi-Language Module with Google Gemini
"""

import os
from pathlib import Path
from typing import Any
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

MODELS_TO_TRY = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash",
    "gemini-1.5-flash-latest",
]

SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
    "Tamil": "ta",
    "Telugu": "te",
    "Marathi": "mr",
}


def get_gemini_api_key() -> str:
    """Reads GEMINI_API_KEY (or fallback GOOGLE_API_KEY) from secrets or .env."""
    api_key = None
    try:
        import streamlit as st
        for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            if key_name in st.secrets:
                api_key = st.secrets[key_name]
                break
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if not api_key or api_key == "your-key-here":
        raise ValueError(
            "GEMINI_API_KEY is missing! Please configure GEMINI_API_KEY in your .env file."
        )

    return api_key.strip().strip('"').strip("'")


def normalize_language(language: str | None) -> str:
    """Validates and normalizes the requested response language."""
    if not language:
        return "English"
    cleaned = language.strip()
    for name in SUPPORTED_LANGUAGES:
        if cleaned.lower() == name.lower() or cleaned.lower() == SUPPORTED_LANGUAGES[name]:
            return name
    return "English"


class LegalAnswerGenerator:
    """
    Generates grounded legal answers (text + multimodal + multi-language)
    using Google Gemini REST API.
    """

    def __init__(self):
        self.api_key = get_gemini_api_key()
        print("LegalAnswerGenerator ready.")

    def _call_gemini(self, payload: dict[str, Any], timeout: int = 45) -> str:
        """Calls Gemini generateContent across fallback models and returns generated text."""
        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": self.api_key,
        }
        last_error = None

        for model_name in MODELS_TO_TRY:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if response.status_code == 200:
                    data = response.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text_parts = [p.get("text", "") for p in parts if p.get("text")]
                        if text_parts:
                            return "\n".join(text_parts).strip()
                    last_error = f"Empty response from {model_name}"
                else:
                    last_error = f"HTTP {response.status_code}: {response.text}"
            except Exception as e:
                last_error = str(e)

        raise RuntimeError(f"Could not generate answer from Gemini: {last_error}")

    def translate_to_english(self, query: str, source_language: str = "English") -> str:
        """
        Translates non-English (or mixed-script) legal queries into clear English
        for accurate semantic retrieval against the English statutory vector store.
        """
        cleaned = (query or "").strip()
        if not cleaned:
            return ""

        lang = normalize_language(source_language)
        if lang == "English" and cleaned.isascii():
            return cleaned

        prompt = (
            f"Translate the following user legal query (language hint: {lang}) into concise, accurate English "
            "suitable for searching Indian statutory legal documents. "
            "Return ONLY the English translation without explanations, quotes, or extra text.\n\n"
            f"User query: {cleaned}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        try:
            translated = self._call_gemini(payload, timeout=20)
            return translated.strip().strip('"') or cleaned
        except Exception:
            return cleaned

    def build_system_instruction(self, language: str = "English") -> str:
        """Builds the strict grounding + target-language system prompt for Gemini."""
        lang = normalize_language(language)
        return (
            "You are NyayaSahay, a helpful and precise Indian Legal-Aid Assistant.\n"
            "Your task is to answer the user's legal question accurately using ONLY the provided "
            "excerpts from official Indian acts, any uploaded user documents, and any attached document images.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. Rely strictly on the information given in the Statutory Context, Uploaded Document Context, "
            "and attached document images. Do not assume or extrapolate beyond what is provided.\n"
            "2. If the provided context and images do not contain enough information to answer the question, "
            f"clearly state (in {lang}) that you could not find sufficient information in the provided legal documents.\n"
            "3. ALWAYS cite your sources inline using brackets, for example: "
            "[Act: A2019-35.pdf, Page 12] for statutory acts, or [Uploaded: filename.pdf, Page 1] / "
            "[Uploaded Image: notice.png] for user-uploaded files.\n"
            "4. At the end of your answer, include a concise 'Sources Cited' list.\n"
            "5. Keep your tone professional, clear, and easy to understand for everyday citizens.\n"
            f"6. LANGUAGE REQUIREMENT: Always respond completely in {lang} "
            "(using its standard native script, except for exact file names or statutory citation tags)."
        )

    def build_prompt(
        self,
        question: str,
        retrieved_chunks: list,
        uploaded_chunks: list | None = None,
        images: list | None = None,
    ) -> str:
        sections: list[str] = []

        if uploaded_chunks:
            doc_blocks = []
            for i, chunk in enumerate(uploaded_chunks, 1):
                source = chunk.get("source", "Uploaded Document")
                page = chunk.get("page", 1)
                text = chunk.get("text", "").strip()
                doc_blocks.append(
                    f"[Uploaded Document {i}]\n"
                    f"File: {source}\n"
                    f"Page: {page}\n"
                    f"Content: {text}"
                )
            sections.append("USER UPLOADED DOCUMENT CONTEXT:\n" + "\n\n".join(doc_blocks))

        if images:
            image_names = ", ".join(img.get("filename", "image") for img in images)
            sections.append(
                f"USER UPLOADED DOCUMENT IMAGES ATTACHED: {image_names}\n"
                "(Read and analyze the attached image(s) carefully as primary document context.)"
            )

        if retrieved_chunks:
            stat_blocks = []
            for i, chunk in enumerate(retrieved_chunks, 1):
                source = chunk.get("source", "Unknown Act")
                page = chunk.get("page", "?")
                text = chunk.get("text", "").strip()
                stat_blocks.append(
                    f"[Statutory Document {i}]\n"
                    f"Act/File: {source}\n"
                    f"Page: {page}\n"
                    f"Content: {text}"
                )
            sections.append("STATUTORY LEGAL CONTEXT:\n" + "\n\n".join(stat_blocks))

        context_str = "\n\n---\n\n".join(sections) if sections else "No textual excerpts available."

        return (
            f"{context_str}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "LEGAL ASSISTANT ANSWER:"
        )

    def generate_answer(
        self,
        question: str,
        retrieved_chunks: list,
        language: str = "English",
        uploaded_chunks: list | None = None,
        images: list | None = None,
    ) -> dict:
        lang = normalize_language(language)
        uploaded_chunks = uploaded_chunks or []
        images = images or []

        if not retrieved_chunks and not uploaded_chunks and not images:
            return {
                "answer": "No relevant legal documents were found in the database for your query.",
                "sources": [],
            }

        prompt = self.build_prompt(
            question=question,
            retrieved_chunks=retrieved_chunks,
            uploaded_chunks=uploaded_chunks,
            images=images,
        )

        parts: list[dict[str, Any]] = [{"text": prompt}]
        for img in images:
            parts.append({
                "inline_data": {
                    "mime_type": img["mime_type"],
                    "data": img["data_b64"],
                }
            })

        payload = {
            "system_instruction": {
                "parts": [{"text": self.build_system_instruction(lang)}]
            },
            "contents": [{"parts": parts}],
        }

        generated_text = self._call_gemini(payload, timeout=45)

        sources: list[dict[str, Any]] = []
        for chunk in uploaded_chunks + retrieved_chunks:
            source_info = {
                "source": chunk.get("source", "Unknown"),
                "page": chunk.get("page", "?"),
                "score": chunk.get("score", 0.0),
                "text": chunk.get("text", ""),
                "is_uploaded": bool(chunk.get("is_uploaded", False)),
            }
            if not any(
                s["source"] == source_info["source"]
                and s["page"] == source_info["page"]
                and s["text"] == source_info["text"]
                for s in sources
            ):
                sources.append(source_info)

        for img in images:
            sources.append({
                "source": img.get("filename", "Uploaded Image"),
                "page": "Image",
                "score": 1.0,
                "text": "Analyzed directly via Gemini multimodal vision.",
                "is_uploaded": True,
            })

        return {
            "answer": generated_text,
            "sources": sources,
        }


if __name__ == "__main__":
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from retriever import LegalRetriever

    retriever = LegalRetriever()
    generator = LegalAnswerGenerator()
    test_question = "What is the Consumer Protection Act?"
    chunks = retriever.retrieve(test_question, top_k=3)
    result = generator.generate_answer(test_question, chunks)
    print("Answer:", result["answer"])
