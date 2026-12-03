"""
app/ui.py - Upgraded Streamlit Chat Interface for NyayaSahay Legal-Aid Assistant
Supports:
- Dark-themed rounded chat input bar with multi-file upload (.pdf, .docx, .txt, .png, .jpg)
- Multi-language RAG (English, Hindi, Kannada, Tamil, Telugu, Marathi)
- Voice-to-Text via Groq whisper-large-v3
- Strict statutory + uploaded document grounding with citations
"""

import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv

# Add the 'app' directory to Python path
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.append(str(APP_DIR))

load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

from document_processor import SessionDocumentStore
from generator import SUPPORTED_LANGUAGES, LegalAnswerGenerator, normalize_language
from retriever import LegalRetriever

GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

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


def get_groq_api_key() -> str | None:
    """Reads GROQ_API_KEY from Streamlit Cloud Secrets first, then .env."""
    api_key = None
    try:
        if "GROQ_API_KEY" in st.secrets:
            api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your-key-here":
        return None
    return api_key.strip().strip('"').strip("'")


def transcribe_with_groq(audio_bytes: bytes, filename: str, mime_type: str, language: str) -> str:
    """Forwards recorded audio bytes to Groq whisper-large-v3 and returns the transcript."""
    groq_key = get_groq_api_key()
    if not groq_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing! Configure GROQ_API_KEY in Streamlit Secrets or .env."
        )

    lang = normalize_language(language)
    lang_code = SUPPORTED_LANGUAGES.get(lang, "en")

    resp = requests.post(
        GROQ_TRANSCRIPTION_URL,
        headers={"Authorization": f"Bearer {groq_key}"},
        files={"file": (filename or "recording.wav", audio_bytes, mime_type or "audio/wav")},
        data={
            "model": "whisper-large-v3",
            "language": lang_code,
            "response_format": "json",
        },
        timeout=45,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Groq transcription failed (HTTP {resp.status_code}): {resp.text}")
    return (resp.json().get("text") or "").strip()


def format_chat_transcript(messages: list) -> str:
    """Formats the chat session history into a clean plain-text transcript."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "=" * 70,
        "NYAYASAHAY - INDIAN LEGAL-AID ASSISTANT CHAT TRANSCRIPT",
        f"Exported on: {timestamp}",
        "=" * 70,
        "",
    ]
    for msg in messages:
        role_label = "CITIZEN (USER)" if msg["role"] == "user" else "NYAYASAHAY (LEGAL ASSISTANT)"
        lines.append(f"[{role_label}]")
        lines.append(msg.get("content", "").strip())

        if msg.get("sources"):
            lines.append("\n  CITED STATUTORY SOURCES:")
            for s_idx, src in enumerate(msg["sources"], 1):
                act_name = src.get("title") or get_act_title(src.get("source", "Unknown"))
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
    initial_sidebar_state="expanded",
)

# Sleek dark-themed styling for chat input bar and controls
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b0e14;
        color: #f1f5f9;
    }
    [data-testid="stSidebar"] {
        background-color: #10141d;
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stChatInput"] {
        background-color: #1a202c !important;
        border: 1px solid rgba(255,255,255,0.12) !important;
        border-radius: 24px !important;
        padding: 4px 8px !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        background-color: #3b82f6 !important;
        color: #ffffff !important;
        border-radius: 999px !important;
    }
    [data-testid="stChatInputSubmitButton"]:disabled {
        background-color: #273244 !important;
        color: #64748b !important;
    }
    .voice-toolbar {
        background: #141923;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- 2. Cache Models & Session Document Store ---
@st.cache_resource(show_spinner="Loading embedding model and legal knowledge base...")
def load_rag_pipeline():
    retriever = LegalRetriever()
    generator = LegalAnswerGenerator()
    doc_store = SessionDocumentStore()
    return retriever, generator, doc_store


try:
    retriever, generator, doc_store = load_rag_pipeline()
    pipeline_ready = True
except Exception as e:
    pipeline_ready = False
    pipeline_error = str(e)


# --- Session State Initialization ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "selected_language" not in st.session_state:
    qp_lang = st.query_params.get("lang")
    st.session_state.selected_language = normalize_language(qp_lang) if qp_lang else "English"

if "voice_transcript" not in st.session_state:
    st.session_state.voice_transcript = ""

if "last_audio_hash" not in st.session_state:
    st.session_state.last_audio_hash = None

if "audio_widget_key" not in st.session_state:
    st.session_state.audio_widget_key = 0

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Namaste! 🙏 I am your **Indian Legal-Aid Assistant**.\n\n"
                "Ask questions about Indian statutory laws, attach legal documents "
                "(`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`) with the **+** button in the chat bar, "
                "switch languages, or use **voice input**."
            ),
            "sources": [],
        }
    ]


# --- 3. Sidebar UI ---
with st.sidebar:
    st.title("⚖️ NyayaSahay")
    st.caption("AI-Powered Indian Legal-Aid Assistant")

    st.markdown("---")
    st.markdown("### 📖 About This Assistant")
    st.info(
        "Answers citizen queries using **Retrieval-Augmented Generation (RAG)**. "
        "Every response is grounded in official Indian acts and any uploaded legal documents."
    )

    top_k = st.slider(
        "Relevant Sections to Retrieve",
        min_value=1,
        max_value=6,
        value=3,
        help="Higher values provide more legal context to Gemini, but take slightly longer.",
    )

    # Uploaded documents in this session
    if pipeline_ready:
        session_files = doc_store.get_files(st.session_state.session_id)
        if session_files:
            st.markdown("### 📎 Uploaded in Session")
            for sf in session_files:
                detail = "Multimodal image" if sf["kind"] == "image" else f"{sf['chunks']} chunks"
                st.markdown(f"- 📄 **{sf['filename']}** *({detail})*")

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

    if len(st.session_state.messages) > 1:
        transcript_text = format_chat_transcript(st.session_state.messages)
        st.download_button(
            label="📥 Download Conversation",
            data=transcript_text,
            file_name=f"NyayaSahay_Chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
            help="Download chat history including questions, answers, and statutory citations.",
        )

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        if pipeline_ready:
            doc_store.clear_session(st.session_state.session_id)
        st.session_state.voice_transcript = ""
        st.session_state.last_audio_hash = None
        st.session_state.audio_widget_key += 1
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Namaste! 🙏 I am your **Indian Legal-Aid Assistant**.\n\n"
                    "Ask questions about Indian statutory laws, attach legal documents "
                    "(`.pdf`, `.docx`, `.txt`, `.png`, `.jpg`), switch languages, or use **voice input**."
                ),
                "sources": [],
            }
        ]
        st.rerun()


# --- 4. Main Chat Interface ---
st.title("🇮🇳 Indian Legal-Aid Assistant")
st.markdown(
    "Verified statutory answers • Multi-language (`English`, `Hindi`, `Kannada`, `Tamil`, `Telugu`, `Marathi`) "
    "• Document upload & Voice input"
)

if not pipeline_ready:
    st.error(f"⚠️ Initialization Error: {pipeline_error}")
    st.stop()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("attachments"):
            st.caption("📎 Attached: " + ", ".join(f"`{a}`" for a in msg["attachments"]))
        st.markdown(msg["content"])
        if msg.get("english_query") and msg.get("language") and msg["language"] != "English":
            st.caption(f"🔎 Search query translated ({msg['language']} → English): *\"{msg['english_query']}\"*")

        if msg.get("sources"):
            with st.expander(f"📚 View Cited Sources & Excerpts ({len(msg['sources'])})"):
                for idx, src in enumerate(msg["sources"], 1):
                    label_prefix = "📎 Uploaded" if src.get("is_uploaded") else "📜 Act"
                    title = src.get("title") or get_act_title(src.get("source", "Unknown"))
                    st.markdown(
                        f"**Source {idx}:** {label_prefix} **{title}** (`{src['source']}`) — "
                        f"**Page {src['page']}** (Relevance: `{src['score']}`)"
                    )
                    if src.get("text"):
                        st.caption(f"*\"{src['text']}\"*")
                    st.divider()

# --- 5. Available Acts & Suggested Questions (Fresh Chat) ---
active_query = None
uploaded_files = []

if len(st.session_state.messages) <= 1:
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
        "What are the remedies available for defective goods or services?",
    ]
    for i, suggestion in enumerate(suggestions):
        col = col1 if i % 2 == 0 else col2
        if col.button(f"👉 {suggestion}", key=f"sug_{i}", use_container_width=True):
            active_query = suggestion


# --- 6. Compact Language + Voice Input Controls ---
st.markdown("---")
ctrl_col1, ctrl_col2 = st.columns([1.2, 2.8])

with ctrl_col1:
    lang_options = list(SUPPORTED_LANGUAGES.keys())
    selected_lang = st.selectbox(
        "🌐 Response & Voice Language",
        options=lang_options,
        index=lang_options.index(st.session_state.selected_language),
        key="lang_selector",
    )
    if selected_lang != st.session_state.selected_language:
        st.session_state.selected_language = selected_lang
        st.query_params["lang"] = selected_lang

with ctrl_col2:
    recorded_audio = st.audio_input(
        "🎙️ Voice Input (Groq Whisper — record, then review/edit below)",
        key=f"voice_rec_{st.session_state.audio_widget_key}",
    )
    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_sig = (len(audio_bytes), hash(audio_bytes[:4096]))
        if audio_sig != st.session_state.last_audio_hash and audio_bytes:
            st.session_state.last_audio_hash = audio_sig
            with st.spinner("Transcribing audio via Groq Whisper..."):
                try:
                    transcript = transcribe_with_groq(
                        audio_bytes=audio_bytes,
                        filename=recorded_audio.name,
                        mime_type=recorded_audio.type,
                        language=st.session_state.selected_language,
                    )
                    if transcript:
                        st.session_state.voice_transcript = transcript
                    else:
                        st.warning("No speech detected in the recording.")
                except Exception as exc:
                    st.error(f"Voice transcription error: {exc}")

# Editable voice transcript review bar (shown when voice input produced text)
if st.session_state.voice_transcript:
    with st.container(border=True):
        st.caption("📝 Voice transcript ready — review or edit before sending:")
        edited_voice = st.text_area(
            "Voice Transcript",
            value=st.session_state.voice_transcript,
            height=80,
            label_visibility="collapsed",
            key="voice_edit_box",
        )
        v_col1, v_col2, _ = st.columns([1, 1, 3])
        if v_col1.button("⬆️ Send Transcript", type="primary", use_container_width=True):
            active_query = edited_voice.strip()
            st.session_state.voice_transcript = ""
            st.session_state.audio_widget_key += 1
        if v_col2.button("✖ Discard", use_container_width=True):
            st.session_state.voice_transcript = ""
            st.session_state.audio_widget_key += 1
            st.rerun()


# --- 7. Main Chat Input Bar (with built-in + File Attachment) ---
chat_val = st.chat_input(
    "Ask a question about Indian laws or attach documents (.pdf, .docx, .txt, .png, .jpg)...",
    accept_file="multiple",
    file_type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
)

if chat_val:
    if isinstance(chat_val, str):
        active_query = chat_val.strip()
    else:
        active_query = (chat_val.text or "").strip()
        uploaded_files = list(chat_val.files or [])
        if not active_query and uploaded_files:
            active_query = (
                "Please analyze the uploaded legal document(s) and summarize the key legal obligations, rights, and issues."
            )

# --- 8. Query Execution ---
if active_query or uploaded_files:
    attachment_names = [f.name for f in uploaded_files]

    if uploaded_files:
        raw_files = []
        for uf in uploaded_files:
            data = uf.getvalue()
            if len(data) > MAX_UPLOAD_BYTES:
                st.error(f"File '{uf.name}' exceeds the 15 MB size limit.")
                st.stop()
            raw_files.append((uf.name, data))
        try:
            doc_store.add_files(st.session_state.session_id, raw_files, retriever.model)
        except Exception as exc:
            st.error(f"Could not process uploaded file(s): {exc}")
            st.stop()

    st.session_state.messages.append({
        "role": "user",
        "content": active_query,
        "attachments": attachment_names,
        "sources": [],
    })

    with st.chat_message("user"):
        if attachment_names:
            st.caption("📎 Attached: " + ", ".join(f"`{a}`" for a in attachment_names))
        st.markdown(active_query)

    target_lang = st.session_state.selected_language

    with st.chat_message("assistant"):
        with st.spinner(f"Searching legal acts and preparing response in {target_lang}..."):
            try:
                english_query = generator.translate_to_english(active_query, source_language=target_lang)
                retrieved_chunks = retriever.retrieve(english_query, top_k=top_k)
                uploaded_chunks = doc_store.retrieve(
                    st.session_state.session_id, english_query, retriever.model, top_k=4
                )
                session_images = doc_store.get_images(st.session_state.session_id)

                result = generator.generate_answer(
                    question=active_query,
                    retrieved_chunks=retrieved_chunks,
                    language=target_lang,
                    uploaded_chunks=uploaded_chunks,
                    images=session_images,
                )
                answer_text = result["answer"]
                full_sources = []
                for src in result.get("sources", []):
                    fname = src.get("source", "Unknown")
                    full_sources.append({
                        "source": fname,
                        "title": fname if src.get("is_uploaded") else get_act_title(fname),
                        "page": src.get("page", "?"),
                        "score": src.get("score", 0.0),
                        "text": src.get("text", ""),
                        "is_uploaded": bool(src.get("is_uploaded", False)),
                    })
            except Exception as exc:
                answer_text = f"⚠️ Error generating response: {exc}"
                english_query = active_query
                full_sources = []

        st.markdown(answer_text)
        if english_query and target_lang != "English":
            st.caption(f"🔎 Search query translated ({target_lang} → English): *\"{english_query}\"*")

        if full_sources:
            with st.expander(f"📚 View Cited Sources & Excerpts ({len(full_sources)})"):
                for idx, src in enumerate(full_sources, 1):
                    label_prefix = "📎 Uploaded" if src.get("is_uploaded") else "📜 Act"
                    st.markdown(
                        f"**Source {idx}:** {label_prefix} **{src['title']}** (`{src['source']}`) — "
                        f"**Page {src['page']}** (Relevance: `{src['score']}`)"
                    )
                    if src.get("text"):
                        st.caption(f"*\"{src['text']}\"*")
                    st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer_text,
        "sources": full_sources,
        "language": target_lang,
        "english_query": english_query,
    })
    st.rerun()
