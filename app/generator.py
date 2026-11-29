"""
app/generator.py - Answer Generation Module with Google Gemini
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Optional: Windows certificate trust store
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import google.generativeai as genai

# Load environment variables from local .env if present
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

CANDIDATE_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]


class LegalAnswerGenerator:
    """
    Connects to Google Gemini to generate answers grounded in retrieved legal excerpts.
    """

    def __init__(self, model_name: str = "gemini-flash-lite-latest"):
        # 1. Read API key from Streamlit Cloud Secrets first, then fallback to local .env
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

        # 2. Configure Google Gemini with REST transport
        genai.configure(api_key=api_key, transport="rest")
        self.model_name = model_name
        print(f"LegalAnswerGenerator ready (using {self.model_name}).")

    def build_prompt(self, question: str, retrieved_chunks: list) -> str:
        """
        Constructs a strict, ground-truth prompt for Gemini with numbered citations.
        """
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
        """
        Generates an answer from Gemini and returns both the answer text and source citations.
        """
        if not retrieved_chunks:
            return {
                "answer": "No relevant legal documents were found in the database for your query.",
                "sources": []
            }

        prompt = self.build_prompt(question, retrieved_chunks)

        response = None
        last_error = None
        for candidate in [self.model_name] + CANDIDATE_MODELS:
            try:
                m = genai.GenerativeModel(candidate)
                response = m.generate_content(prompt)
                if response and response.text:
                    break
            except Exception as e:
                last_error = e
                continue

        if not response or not response.text:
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
            "answer": response.text,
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
