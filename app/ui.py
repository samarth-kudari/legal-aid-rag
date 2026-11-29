"""
app/ui.py - Streamlit Chat Interface for Legal-Aid Assistant

Phase 6 Goal:
1. Provide a clean, intuitive web chat UI using Streamlit.
2. Cache the heavy models (retriever and generator) using @st.cache_resource for instant replies.
3. Manage conversation history with st.session_state.
4. Render inline citations and an expandable "Sources Cited" drawer showing exact pages and excerpts.
"""

import sys
from pathlib import Path
import streamlit as st

# Add the 'app' directory to Python path so retriever and generator import cleanly
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.append(str(APP_DIR))

from retriever import LegalRetriever
from generator import LegalAnswerGenerator

# --- 1. Streamlit Page Configuration ---
st.set_page_config(
    page_title="NyayaSahay - Indian Legal-Aid Assistant",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --- 2. Cache Models for High Performance ---
@st.cache_resource(show_spinner="Loading embedding model and legal knowledge base...")
def load_rag_pipeline():
    """
    Initializes the retriever and generator once.
    Streamlit caches them in memory so they don't reload on every button click.
    """
    retriever = LegalRetriever()
    generator = LegalAnswerGenerator()
    return retriever, generator


# Try loading the RAG pipeline; show a friendly error if something is missing
try:
    retriever, generator = load_rag_pipeline()
    pipeline_ready = True
except Exception as e:
    pipeline_ready = False
    pipeline_error = str(e)


# --- 3. Sidebar UI ---
with st.sidebar:
    st.title("⚖️ NyayaSahay")
    st.caption("AI-Powered Indian Legal-Aid Assistant")

    st.markdown("---")
    st.markdown("### 📖 About This Assistant")
    st.info(
        "Answers legal queries using **Retrieval-Augmented Generation (RAG)**. "
        "Every response is strictly grounded in official Indian acts with exact source and page citations."
    )

    # Retrieval tuning slider
    top_k = st.slider(
        "Relevant Sections to Retrieve",
        min_value=1,
        max_value=6,
        value=3,
        help="Higher values provide more legal context to Gemini, but take slightly longer."
    )

    # List indexed acts
    st.markdown("### 📚 Indexed Acts in Database")
    pdf_dir = PROJECT_ROOT / "data" / "pdfs"
    if pdf_dir.exists():
        pdf_files = list(pdf_dir.glob("*.pdf"))
        if pdf_files:
            for pdf in pdf_files:
                st.markdown(f"- 📄 `{pdf.name}`")
        else:
            st.warning("No PDFs found in `data/pdfs/`.")
    else:
        st.warning("`data/pdfs/` folder not found.")

    st.markdown("---")

    # Reset chat button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- 4. Main Chat Interface ---
st.title("🇮🇳 Indian Legal-Aid Assistant")
st.markdown(
    "Ask any question about consumer protection, RTI, or indexed acts. "
    "Answers are backed by official statutory text."
)

if not pipeline_ready:
    st.error(f"⚠️ Initialization Error: {pipeline_error}")
    st.stop()

# Initialize message history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Namaste! 🙏 I am your **Indian Legal-Aid Assistant**.\n\n"
                "You can ask me questions about Indian laws (e.g., *Consumer Protection Act*, *RTI Act*, etc.). "
                "I will answer based strictly on verified statutory text and provide exact Act and page citations."
            ),
            "sources": []
        }
    ]

# Display all previous messages in chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # If this assistant message has sources, show them in an expander
        if msg.get("sources"):
            with st.expander("📚 View Cited Sources & Excerpts"):
                for idx, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Source {idx}:** `{src['source']}` — **Page {src['page']}** (Relevance: `{src['score']}`)")
                    if src.get("text"):
                        st.caption(f"*\"{src['text']}\"*")
                    st.divider()


# --- 5. User Input Handling ---
if user_question := st.chat_input("Ask a question (e.g., What are consumer rights regarding misleading ads?)..."):
    # 1. Append and display user's question
    st.session_state.messages.append({
        "role": "user",
        "content": user_question,
        "sources": []
    })
    with st.chat_message("user"):
        st.markdown(user_question)

    # 2. Retrieve context and generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching legal acts and preparing citation..."):
            # Step A: Retrieve top-k relevant chunks
            retrieved_chunks = retriever.retrieve(user_question, top_k=top_k)

            # Step B: Generate grounded answer via Gemini
            result = generator.generate_answer(user_question, retrieved_chunks)
            answer_text = result["answer"]

            # Step C: Pair chunks with source metadata for expander
            full_sources = []
            for chunk in retrieved_chunks:
                full_sources.append({
                    "source": chunk.get("source", "Unknown"),
                    "page": chunk.get("page", "?"),
                    "score": chunk.get("score", 0.0),
                    "text": chunk.get("text", "")
                })

        # Step D: Display assistant answer
        st.markdown(answer_text)

        # Step E: Display expandable sources
        if full_sources:
            with st.expander("📚 View Cited Sources & Excerpts"):
                for idx, src in enumerate(full_sources, 1):
                    st.markdown(f"**Source {idx}:** `{src['source']}` — **Page {src['page']}** (Relevance: `{src['score']}`)")
                    st.caption(f"*\"{src['text']}\"*")
                    st.divider()

    # 3. Save assistant response into session state history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": full_sources
    })
