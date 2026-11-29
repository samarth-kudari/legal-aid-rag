"""
app/generator.py - Answer Generation Module with Google Gemini
"""

import os
from pathlib import Path
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

MODELS_TO_TRY = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-1.5-flash-latest"
]


class LegalAnswerGenerator:
    """
    Generates grounded legal answers using Google Gemini REST API.
    """

    def __init__(self):
        # 1. Fetch API key from Streamlit Cloud Secrets first, then fallback to local .env
        api_key = None
        try:
            import streamlit as st
            if "GOOGLE_API_KEY" in st.secrets:
                api_key = st.secrets["GOOGLE_API_KEY"]
        except Exception:
            pass

        if not api_key:
            api_key = os.getenv("GOOGLE_API_KEY")

        if not api_key or api_key == "your-key-here":
            raise ValueError(
                "GOOGLE_API_KEY is missing! Please configure it in your Streamlit Cloud Secrets or local .env file."
            )

        self.api_key = api_key.strip().strip('"').strip("'")
        print("LegalAnswerGenerator ready.")

    def build_prompt(self, question: str, retrieved_chunks: list) -> str:
        context_blocks = []
        for i, chunk in enumerate(retrieved_chunks, 1):
            source = chunk.get("source", "Unknown Act")
            page = chunk.get("page", "?")
            text = chunk.get("text", "").strip()

            context_blocks.append(
                f"[Source Document {i}]\n"
                f"Act/File: {source}\n"
                f"Page: {page}\n"
                f"Content: {text}"
            )

        context_str = "\n\n".join(context_blocks)

        prompt = f"""You are a helpful and precise Indian Legal-Aid Assistant.
Your task is to answer the user's legal question accurately using ONLY the provided excerpts from official Indian acts.

CRITICAL INSTRUCTIONS:
1. Rely strictly on the information given in the Context below. Do not assume or extrapolate beyond the provided text.
2. If the provided context does not contain enough information to answer the question, state:
   "I could not find sufficient information in the provided legal documents to answer this question."
3. ALWAYS cite your sources inline using brackets indicating the Act and Page number, for example: [Act: A2019-35.pdf, Page 12].
4. At the end of your answer, provide a short "Sources Cited" list.
5. Keep your tone professional, clear, and easy to understand for everyday citizens.

CONTEXT:
{context_str}

USER QUESTION:
{question}

LEGAL ASSISTANT ANSWER:"""
        return prompt

    def generate_answer(self, question: str, retrieved_chunks: list) -> dict:
        if not retrieved_chunks:
            return {
                "answer": "No relevant legal documents were found in the database for your query.",
                "sources": []
            }

        prompt = self.build_prompt(question, retrieved_chunks)

        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ]
        }
        headers = {
            "Content-Type": "application/json",
            "X-goog-api-key": self.api_key
        }

        generated_text = None
        last_error = None

        for model_name in MODELS_TO_TRY:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=30)
                if response.status_code == 200:
                    data = response.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        if parts:
                            generated_text = parts[0].get("text", "")
                            break
                else:
                    last_error = f"HTTP {response.status_code}: {response.text}"
            except Exception as e:
                last_error = str(e)

        if not generated_text:
            raise RuntimeError(f"Could not generate answer from Gemini: {last_error}")

        sources = []
        for chunk in retrieved_chunks:
            source_info = {
                "source": chunk.get("source", "Unknown"),
                "page": chunk.get("page", "?"),
                "score": chunk.get("score", 0.0)
            }
            if source_info not in sources:
                sources.append(source_info)

        return {
            "answer": generated_text,
            "sources": sources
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
