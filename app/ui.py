"""
app/ui.py - Streamlit Chat Interface for Legal-Aid Assistant
"""

import sys
from pathlib import Path
import streamlit as st

# Add the 'app' directory to Python path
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
    retriever = LegalRetriever()
    generator = LegalAnswerGenerator()
    return retriever, generator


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

# --- 5. Question Suggestion Boxes (Shown when conversation is fresh) ---
active_query = None

if len(st.session_state.messages) <= 1:
    st.markdown("##### 💡 Suggested Questions to get started:")
    col1, col2 = st.columns(2)

    suggestions = [
        "What are consumer rights regarding misleading advertisements?",
        "What constitutes an unfair trade practice under Consumer Protection Act?",
        "Who can file a consumer complaint and where?",
        "What are the remedies available for defective goods or services?"
    ]

    for i, suggestion in enumerate(suggestions):
        col = col1 if i % 2 == 0 else col2
        if col.button(f"👉 {suggestion}", key=f"sug_{i}", use_container_width=True):
            active_query = suggestion

# --- 6. User Input Handling ---
chat_input_val = st.chat_input("Ask a question about Indian laws (or click a suggestion above)...")
if chat_input_val:
    active_query = chat_input_val

if active_query:
    # 1. Append and display user's question
    st.session_state.messages.append({
        "role": "user",
        "content": active_query,
        "sources": []
    })
    with st.chat_message("user"):
        st.markdown(active_query)

    # 2. Retrieve context and generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching legal acts and preparing citation..."):
            retrieved_chunks = retriever.retrieve(active_query, top_k=top_k)
            result = generator.generate_answer(active_query, retrieved_chunks)
            answer_text = result["answer"]

            full_sources = []
            for chunk in retrieved_chunks:
                full_sources.append({
                    "source": chunk.get("source", "Unknown"),
                    "page": chunk.get("page", "?"),
                    "score": chunk.get("score", 0.0),
                    "text": chunk.get("text", "")
                })

        # Display assistant answer
        st.markdown(answer_text)

        # Display expandable sources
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
    st.rerun()
