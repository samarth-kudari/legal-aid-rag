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
- **Fast Generation**: Powered by **Google Gemini** (`gemini-flash-lite-latest`) with REST transport.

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
│   ├── retriever.py      # Semantic similarity search using Qdrant
│   ├── generator.py      # Grounded answer synthesis via Google Gemini
│   └── ui.py             # Streamlit chat interface with citation expander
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

### 2. Configure Your API Key

1. Create a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Open `.env` and add:
   ```env
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

### 3. Add Law PDFs & Run Ingestion

Drop any Indian act PDF into `data/pdfs/` (e.g., from [India Code](https://www.indiacode.nic.in/)), then run:

```cmd
python scripts\ingest.py
```

### 4. Launch the Web Application

```cmd
streamlit run app\ui.py
```

The app will open automatically in your browser at `https://legal-aid-rag-hnqvfltmbz8psqsjdffbvr.streamlit.app/`.

---

## 🛠️ Tech Stack

- **Language**: Python 3.10+
- **PDF Extraction**: `PyMuPDF` (`fitz`)
- **Embedding Model**: `BAAI/bge-small-en-v1.5` via `sentence-transformers`
- **Vector Database**: `Qdrant` (Embedded Local Mode)
- **Large Language Model**: `Google Gemini` via `google-generativeai`
- **Web Interface**: `Streamlit`
- **Environment Management**: `python-dotenv`
