# ⚖️ NyayaSahay - Indian Legal-Aid Assistant (RAG)

An end-to-end **Retrieval-Augmented Generation (RAG)** assistant that answers citizen queries about Indian statutory laws (Consumer Protection Act 2019, RTI Act 2005, etc.) using official PDF documents and strictly cites source Acts and page numbers.

Built as a portfolio project demonstrating local vector storage, dense embeddings, prompt engineering, and conversational UI.

---

## 🌟 Key Features

- **Strict Source Grounding**: Synthesizes answers based solely on retrieved statutory provisions; prevents AI hallucinations.
- **Granular Legal Citations**: Every claim cites the exact Act and Page number (e.g., `[Act: A2019-35.pdf, Page 12]`).
- **Citation Drawer**: Users can inspect the exact statutory excerpts and semantic similarity scores via an expandable UI.
- **Local & Private Vector Database**: Uses **Qdrant** in local embedded mode (no Docker required).
- **Free Local Embeddings**: Dense 384-dimensional vector embeddings generated locally with `BAAI/bge-small-en-v1.5`.
- **Fast Generation**: Powered by **Google Gemini** (`gemini-flash-lite-latest` / `gemini-flash-latest`) with REST transport.
- **Document Upload & Multimodal Vision**: Attach `.pdf`, `.docx`, `.txt`, `.png`, or `.jpg` legal documents directly in the chat bar to query against them alongside statutory Acts.
- **Multi-Language RAG**: Supports **English, Hindi, Kannada, Tamil, Telugu, and Marathi** with internal English query translation for accurate retrieval and native-language responses.
- **Voice-to-Text**: Browser `MediaRecorder` audio capture transcribed via **Groq `whisper-large-v3`** into the chat input box.

---

## 🏗️ Architecture & Workflow

```
[Official Indian Law PDFs]
          │
          ▼  (PyMuPDF / fitz)
[Page-by-Page Extraction & Sliding Window Chunking (500 chars / 100 overlap)]
          │
          ▼  (sentence-transformers: BAAI/bge-small-en-v1.5)
[384-dimensional Dense Embeddings]
          │
          ▼
[Local Qdrant Vector Store (qdrant_data/)]
          │
  User Question ──► [Query Embedding] ──► [Cosine Similarity Search]
                                                     │
                                                     ▼
                                          [Top-K Legal Chunks + Metadata]
                                                     │
                                                     ▼
                                         [Strict Grounding Prompt]
                                                     │
                                                     ▼
                                          [Google Gemini API]
                                                     │
                                                     ▼
                                 [Answer + Inline Citations + Excerpts]
```

---

## 📂 Project Structure

```
legal-aid-rag/
├── .env                  # Secrets: GOOGLE_API_KEY
├── .gitignore            # Excludes venv, .env, and qdrant_data
├── requirements.txt      # Dependency pinning
├── README.md             # Project documentation
│
├── data/
│   └── pdfs/             # Official Indian Act PDFs (e.g., Consumer Protection Act)
│
├── scripts/
│   └── ingest.py         # Parses PDFs, chunks text, embeds, and stores in Qdrant
│
├── app/
│   ├── document_processor.py  # Parses .pdf/.docx/.txt/.png/.jpg & session vector store
│   ├── retriever.py           # Semantic similarity search using Qdrant
│   ├── generator.py           # Grounded, multi-language & multimodal Gemini synthesis
│   ├── server.py              # FastAPI backend (/api/chat, /api/transcribe, /api/acts)
│   ├── static/                # Sleek dark-themed web chat frontend
│   └── ui.py                  # Legacy Streamlit chat interface
│
└── qdrant_data/          # Auto-generated local vector database storage
```

---

## 🚀 Getting Started

### 1. Clone & Set Up Virtual Environment

```cmd
cd legal-aid-rag
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Your API Keys

1. Create a Gemini API key at [Google AI Studio](https://aistudio.google.com/apikey) and a Groq API key at [Groq Console](https://console.groq.com/keys).
2. Open `.env` and add:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GROQ_API_KEY=your_groq_api_key_here
   ```

### 3. Add Law PDFs & Run Ingestion

Drop any Indian act PDF into `data/pdfs/` (e.g., from [India Code](https://www.indiacode.nic.in/)), then run:

```cmd
python scripts\ingest.py
```

### 4. Launch the Web Application

Start the upgraded FastAPI web interface (with file upload, multi-language RAG, and voice input):

```cmd
uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

*(Optional)* You can still launch the legacy Streamlit interface with:

```cmd
streamlit run app\ui.py
```

---

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **PDF Extraction**: `PyMuPDF` (`fitz`)
- **Embedding Model**: `BAAI/bge-small-en-v1.5` via `sentence-transformers`
- **Vector Database**: `Qdrant` (Embedded Local Mode)
- **Large Language Model**: `Google Gemini` via `google-generativeai`
- **Web Interface**: `Streamlit`
- **Environment Management**: `python-dotenv`
