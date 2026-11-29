"""
scripts/ingest.py - PDF Parsing, Chunking, Embedding & Qdrant Storage

Phase 2 & Phase 3 complete pipeline:
1. Extract text from each PDF in data/pdfs/ using PyMuPDF.
2. Chunk text with sliding window and overlap, preserving page and source metadata.
3. Generate 384-dimensional dense embeddings using BAAI/bge-small-en-v1.5.
4. Store chunks and embeddings into a local Qdrant vector database (stored in qdrant_data/).
"""

import os
import sys
from pathlib import Path

# Optional: Enable Windows system certificate trust store if available
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import fitz  # PyMuPDF
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models

# Constants
COLLECTION_NAME = "legal_docs"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384  # bge-small-en-v1.5 outputs 384-dimensional vectors


def extract_chunks_from_pdf(pdf_path: str, chunk_size: int = 500, chunk_overlap: int = 100):
    """
    Reads a single PDF file and breaks its pages into chunks with metadata.
    """
    doc = fitz.open(pdf_path)
    file_name = Path(pdf_path).name
    chunks = []

    for page_num in range(len(doc)):
        page = doc[page_num]
        page_text = page.get_text("text").strip()

        if not page_text:
            continue

        cleaned_text = " ".join(page_text.split())

        if len(cleaned_text) <= chunk_size:
            chunks.append({
                "text": cleaned_text,
                "source": file_name,
                "page": page_num + 1
            })
            continue

        start = 0
        while start < len(cleaned_text):
            end = start + chunk_size
            chunk_slice = cleaned_text[start:end]

            chunks.append({
                "text": chunk_slice,
                "source": file_name,
                "page": page_num + 1
            })

            start += (chunk_size - chunk_overlap)

    return chunks


def load_all_pdfs(pdf_dir: str):
    """
    Scans data/pdfs/ directory for all PDF files and processes each one.
    """
    pdf_folder = Path(pdf_dir)
    pdf_files = list(pdf_folder.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {pdf_dir}")
        return []

    print(f"Found {len(pdf_files)} PDF file(s) in {pdf_dir}:")
    all_chunks = []

    for pdf in pdf_files:
        print(f"  -> Reading {pdf.name}...")
        chunks = extract_chunks_from_pdf(str(pdf))
        print(f"     Extracted {len(chunks)} chunks.")
        all_chunks.extend(chunks)

    return all_chunks


def setup_qdrant_collection(client: QdrantClient, collection_name: str, vector_size: int):
    """
    Ensures the Qdrant collection exists and is configured for cosine similarity.
    """
    if client.collection_exists(collection_name):
        print(f"Recreating existing collection '{collection_name}' for a fresh ingest...")
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        ),
    )
    print(f"Collection '{collection_name}' ready (vector size: {vector_size}, distance: Cosine).")


def ingest_to_qdrant(chunks: list, qdrant_path: str):
    """
    Embeds all chunks and saves them into the local Qdrant database.
    """
    if not chunks:
        print("No chunks to index.")
        return

    print("\n" + "=" * 60)
    print("PHASE 3: Embedding & Storing into Qdrant")
    print("=" * 60)

    # 1. Load the embedding model
    print(f"\n1. Loading embedding model ({EMBEDDING_MODEL_NAME})...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("   Model loaded successfully.")

    # 2. Connect to local Qdrant
    print(f"\n2. Connecting to local Qdrant at: {qdrant_path}")
    client = QdrantClient(path=qdrant_path)
    setup_qdrant_collection(client, COLLECTION_NAME, VECTOR_SIZE)

    # 3. Create embeddings in batches
    print(f"\n3. Generating embeddings for {len(chunks)} text chunks...")
    texts = [c["text"] for c in chunks]
    
    # encode in batches so it displays steady progress
    batch_size = 64
    all_vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=True)

    # 4. Upload points to Qdrant
    print("\n4. Uploading vectors and metadata to Qdrant...")
    points = []
    for i, (chunk, vector) in enumerate(zip(chunks, all_vectors)):
        points.append(
            models.PointStruct(
                id=i,
                vector=vector.tolist(),
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"]
                }
            )
        )

    # Upload in chunks of 200 points
    upload_batch_size = 200
    for start_idx in range(0, len(points), upload_batch_size):
        end_idx = start_idx + upload_batch_size
        batch = points[start_idx:end_idx]
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch
        )

    # 5. Verify the collection count
    collection_info = client.get_collection(COLLECTION_NAME)
    print(f"\nSUCCESS! Indexed {collection_info.points_count} points in Qdrant collection '{COLLECTION_NAME}'.")
    print(f"Data stored locally in folder: {qdrant_path}")
    try:
        client.close()
    except Exception:
        pass


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    pdf_directory = base_dir / "data" / "pdfs"
    qdrant_db_path = str(base_dir / "qdrant_data")

    # Step 1: Chunk PDFs
    chunks = load_all_pdfs(str(pdf_directory))

    # Step 2: Embed and store into Qdrant
    ingest_to_qdrant(chunks, qdrant_db_path)
