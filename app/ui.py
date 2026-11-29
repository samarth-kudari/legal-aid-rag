"""
app/ui.py - Streamlit Chat Interface for Legal-Aid Assistant
"""

import sys
from pathlib import Path
from datetime import datetime
import streamlit as st

# Add the 'app' directory to Python path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.append(str(APP_DIR))

from retriever import LegalRetriever
from generator import LegalAnswerGenerator

# --- Friendly Name Mapping for Indian Acts ---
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
    """Returns official human-readable Act title if mapped, otherwise the filename."""
    return ACT_NAME_MAP.get(filename, filename.replace(".pdf", ""))


def format_chat_transcript(messages: list) -> str:
    """Formats the chat session history into a clean plain-text transcript."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 70,
        "NYAYASAHAY - INDIAN LEGAL-AID ASSISTANT CHAT TRANSCRIPT",
        f"Exported on: {timestamp}",
        "=" * 70,
        ""
    ]
    for msg in messages:
        role_label = "CITIZEN (USER)" if msg["role"] == "user" else "NYAYASAHAY (LEGAL ASSISTANT)"
        lines.append(f"[{role_label}]")
        lines.append(msg.get("content", "").strip())

        if msg.get("sources"):
            lines.append("\n  CITED STATUTORY SOURCES:")
            for s_idx, src in enumerate(msg["sources"], 1):
                act_name = get_act_title(src.get("source", "Unknown"))
                lines.append(
                    f"  {s_idx}. {act_name} (File: {src.get('source')}, Page {src.get('page')}, Relevance: {src.get('score')})"
                )
        lines.append("-" * 70)
        lines.append("")
    return "\n".join(lines)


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
        "Answers citizen queries using **Retrieval-Augmented Generation (RAG)**. "
        "Every response is strictly grounded in official Indian acts with exact statutory citations."
    )

    # Retrieval tuning slider
    top_k = st.slider(
        "Relevant Sections to Retrieve",
        min_value=1,
        max_value=6,
        value=3,
        help="Higher values provide more legal context to Gemini, but take slightly longer."
    )

    # List indexed acts in sidebar
    st.markdown("### 📚 Indexed Acts in Database")
    pdf_dir = PROJECT_ROOT / "data" / "pdfs"
    if pdf_dir.exists():
        pdf_files = sorted(list(pdf_dir.glob("*.pdf")))
        if pdf_files:
            for pdf in pdf_files:
                title = get_act_title(pdf.name)
                st.markdown(f"- 📜 **{title}**  \n  *(File: `{pdf.name}`)*")
        else:
            st.warning("No PDFs found in `data/pdfs/`.")
    else:
        st.warning("`data/pdfs/` folder not found.")

    st.markdown("---")
    st.markdown("### ⚙️ Session Controls")

    # Download chat transcript if there are messages
    if "messages" in st.session_state and len(st.session_state.messages) > 1:
        transcript_text = format_chat_transcript(st.session_state.messages)
        st.download_button(
            label="📥 Download Conversation",
            data=transcript_text,
            file_name=f"NyayaSahay_Chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
            help="Download chat history including questions, answers, and statutory citations."
        )

    # Reset chat button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# --- 4. Main Chat Interface ---
st.title("🇮🇳 Indian Legal-Aid Assistant")
st.markdown(
    "Ask any legal question. Responses are synthesized from verified statutory provisions "
    "with exact Act and page citations."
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
                "You can ask me questions about Indian statutory laws. "
                "I will answer based strictly on verified statutory text and cite the exact Act and page numbers."
            ),
            "sources": []
        }
    ]

# Display all previous messages in chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg.get("sources"):
            with st.expander("📚 View Cited Sources & Statutory Excerpts"):
                for idx, src in enumerate(msg["sources"], 1):
                    act_name = get_act_title(src['source'])
                    st.markdown(f"**Source {idx}:** 📜 **{act_name}** (`{src['source']}`) — **Page {src['page']}** (Relevance: `{src['score']}`)")
                    if src.get("text"):
                        st.caption(f"*\"{src['text']}\"*")
                    st.divider()

# --- 5. Available Acts & Suggested Questions (Shown on fresh chat) ---
active_query = None

if len(st.session_state.messages) <= 1:
    # A. Display Available Acts Card
    with st.expander("📜 View All Available Acts in Knowledge Base", expanded=True):
        pdf_dir = PROJECT_ROOT / "data" / "pdfs"
        if pdf_dir.exists():
            pdf_files = sorted(list(pdf_dir.glob("*.pdf")))
            cols = st.columns(2)
            for i, pdf in enumerate(pdf_files):
                title = get_act_title(pdf.name)
                col = cols[i % 2]
                col.markdown(f"✅ **{title}** (`{pdf.name}`)")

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
        with st.spinner("Searching legal acts and preparing citations..."):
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
            with st.expander("📚 View Cited Sources & Statutory Excerpts"):
                for idx, src in enumerate(full_sources, 1):
                    act_name = get_act_title(src['source'])
                    st.markdown(f"**Source {idx}:** 📜 **{act_name}** (`{src['source']}`) — **Page {src['page']}** (Relevance: `{src['score']}`)")
                    st.caption(f"*\"{src['text']}\"*")
                    st.divider()

    # 3. Save assistant response into session state history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": full_sources
    })
    st.rerun()
