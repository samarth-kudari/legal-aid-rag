"""
app/retriever.py - Document Retrieval Module
"""

import sys
from pathlib import Path

# Optional: Windows certificate trust store
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Configuration constants
BASE_DIR = Path(__file__).resolve().parent.parent
QDRANT_PATH = str(BASE_DIR / "qdrant_data")
COLLECTION_NAME = "legal_docs"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class LegalRetriever:
    """
    Handles similarity search over indexed legal documents in Qdrant.
    """

    def __init__(self, qdrant_path: str = QDRANT_PATH, collection_name: str = COLLECTION_NAME):
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name

        print("Initializing LegalRetriever...")
        # 1. Load the embedding model (cached locally)
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # 2. Remove any stale lock file left behind by Streamlit hot-reloads
        lock_file = Path(self.qdrant_path) / ".lock"
        if lock_file.exists():
            try:
                lock_file.unlink()
            except Exception:
                pass

        # 3. Connect to Qdrant
        self.client = QdrantClient(path=self.qdrant_path)

        # 4. Check if collection exists; if not, auto-ingest
        if not self.client.collection_exists(self.collection_name):
            print(f"Collection '{self.collection_name}' not found. Ingesting from data/pdfs...")
            self.client.close()

            # Clean lock again before ingest script
            if lock_file.exists():
                try:
                    lock_file.unlink()
                except Exception:
                    pass

            sys.path.append(str(BASE_DIR))
            from scripts.ingest import load_all_pdfs, ingest_to_qdrant
            pdf_dir = str(BASE_DIR / "data" / "pdfs")
            chunks = load_all_pdfs(pdf_dir)
            ingest_to_qdrant(chunks, self.qdrant_path)

            # Re-open client after ingestion
            if lock_file.exists():
                try:
                    lock_file.unlink()
                except Exception:
                    pass
            self.client = QdrantClient(path=self.qdrant_path)

        print("LegalRetriever ready.")

    def retrieve(self, query: str, top_k: int = 4):
        """
        Takes a question string and returns the top_k most similar document chunks.
        """
        query_vector = self.model.encode(query).tolist()

        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k
        )

        retrieved_chunks = []
        for point in search_result.points:
            retrieved_chunks.append({
                "text": point.payload.get("text", ""),
                "source": point.payload.get("source", "Unknown"),
                "page": point.payload.get("page", 0),
                "score": round(float(point.score), 4)
            })

        return retrieved_chunks


if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 4 TEST: Query Retrieval from Qdrant")
    print("=" * 60)

    retriever = LegalRetriever()
    test_query = "What happens if a cheque bounces under the Negotiable Instruments Act?"
    print(f"\nQuestion: \"{test_query}\"")
    print("\nSearching Qdrant for top 3 matching chunks...\n")

    results = retriever.retrieve(test_query, top_k=3)
    for i, res in enumerate(results, 1):
        print(f"--- MATCH #{i} (Similarity Score: {res['score']}) ---")
        print(f"Source Act : {res['source']}")
        print(f"Page Number: {res['page']}")
        print(f"Excerpt    : {res['text'][:250]}...")
        print()
