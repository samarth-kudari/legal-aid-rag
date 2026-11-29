"""
app/generator.py - Answer Generation Module with Google Gemini

Phase 5 Goal:
1. Load the GOOGLE_API_KEY securely from the .env file.
2. Format the retrieved chunks (text, act name, page) into a structured prompt context.
3. Instruct Gemini to answer the user's question accurately and cite the source acts & pages.
4. Return the generated answer and the source citations.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Optional: Enable Windows certificate trust store
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import google.generativeai as genai

# Load environment variables from .env located at the project root
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

# Supported models list in priority order
CANDIDATE_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash",
]


class LegalAnswerGenerator:
    """
    Connects to Google Gemini to generate answers grounded in retrieved legal excerpts.
    """

    def __init__(self, model_name: str = "gemini-flash-lite-latest"):
        api_key = os.getenv("GOOGLE_API_KEY")

        # Also check Streamlit Cloud secrets if running on Streamlit
        if not api_key or api_key == "your-key-here":
            try:
                import streamlit as st
                if "GOOGLE_API_KEY" in st.secrets:
                    api_key = st.secrets["GOOGLE_API_KEY"]
            except Exception:
                pass

        if not api_key or api_key == "your-key-here":
            raise ValueError(
                "\n[!] GOOGLE_API_KEY is missing or invalid in your .env file or Streamlit secrets.\n"
                "    1. Open .env in your project folder (or add to Streamlit Secrets).\n"
                "    2. Get a free key from: https://aistudio.google.com/apikey\n"
                "    3. Set GOOGLE_API_KEY=AIzaSy...\n"
            )

        # Configure Google Gemini client with REST transport for Windows compatibility
        genai.configure(api_key=api_key, transport="rest")

        self.model_name = model_name
        self.model = genai.GenerativeModel(self.model_name)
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

        # Attempt generation with primary model, fallback gracefully if model alias changes
        response = None
        for candidate in [self.model_name] + CANDIDATE_MODELS:
            try:
                m = genai.GenerativeModel(candidate)
                response = m.generate_content(prompt)
                break
            except Exception:
                continue

        if not response:
            raise RuntimeError("Could not generate a response from Gemini. Please check your API key and network connection.")

        # Collect unique source citations for UI display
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

    print("=" * 60)
    print("PHASE 5 TEST: End-to-End RAG (Retrieval + Gemini Generation)")
    print("=" * 60)

    # 1. Initialize retriever and generator
    retriever = LegalRetriever()
    generator = LegalAnswerGenerator()

    # 2. Test question
    test_question = "What are unfair trade practices according to the Consumer Protection Act?"
    print(f"\nUser Question: \"{test_question}\"")

    # 3. Retrieve relevant chunks
    print("\nRetrieving chunks from Qdrant...")
    chunks = retriever.retrieve(test_question, top_k=3)
    print(f"Retrieved {len(chunks)} relevant chunks.")

    # 4. Generate answer with Gemini
    print("\nGenerating grounded answer via Google Gemini API...\n")
    result = generator.generate_answer(test_question, chunks)

    print("=" * 60)
    print("ASSISTANT'S ANSWER:")
    print("=" * 60)
    print(result["answer"])

    print("\n" + "=" * 60)
    print("METADATA SOURCES CITED:")
    print("=" * 60)
    for s in result["sources"]:
        print(f"- {s['source']} (Page {s['page']}) [Similarity: {s['score']}]")
