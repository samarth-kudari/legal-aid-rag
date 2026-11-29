"""
app/retriever.py - Document Retrieval Module

Phase 4 Goal:
1. Accept a user's natural language question (e.g., "What are consumer rights?").
2. Convert that question into a 384-dimensional vector using BAAI/bge-small-en-v1.5.
3. Search Qdrant vector database using Cosine Similarity.
4. Return the top-k most relevant chunks along with act source and page numbers.
"""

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


    def __init__(self, qdrant_path: str = QDRANT_PATH, collection_name: str = COLLECTION_NAME):
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name

        print("Initializing LegalRetriever...")
        # 1. Load the embedding model (cached locally)
        self.model = SentenceTransformer(EMBEDDING_MODEL_NAME)

        # 2. Check if collection exists (close temp client right after to avoid file lock)
        temp_client = QdrantClient(path=self.qdrant_path)
        exists = temp_client.collection_exists(self.collection_name)
        temp_client.close()

        # 3. If collection doesn't exist, auto-ingest the PDFs
        if not exists:
            print(f"Collection '{self.collection_name}' not found. Running auto-ingestion from data/pdfs...")
            import sys
            sys.path.append(str(BASE_DIR))
            from scripts.ingest import load_all_pdfs, ingest_to_qdrant
            pdf_dir = str(BASE_DIR / "data" / "pdfs")
            chunks = load_all_pdfs(pdf_dir)
            ingest_to_qdrant(chunks, self.qdrant_path)

        # 4. Connect our permanent client
        self.client = QdrantClient(path=self.qdrant_path)
        print("LegalRetriever ready.")

    def retrieve(self, query: str, top_k: int = 4):
        """
        Takes a question string and returns the top_k most similar document chunks.

        Returns a list of dictionaries:
        [
            {
                "text": "text content...",
                "source": "A2019-35.pdf",
                "page": 12,
                "score": 0.81
            },
            ...
        ]
        """
        # 1. Convert user's question into a 384-dim vector
        query_vector = self.model.encode(query).tolist()

        # 2. Query Qdrant for closest vectors using cosine similarity
        search_result = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k
        )

        # 3. Format into a clean, easy-to-use list of results
        retrieved_chunks = []
        for point in search_result.points:
            retrieved_chunks.append({
                "text": point.payload.get("text", ""),
                "source": point.payload.get("source", "Unknown"),
                "page": point.payload.get("page", 0),
                "score": round(float(point.score), 4)  # cosine similarity score
            })

        return retrieved_chunks


if __name__ == "__main__":
    print("=" * 60)
    print("PHASE 4 TEST: Query Retrieval from Qdrant")
    print("=" * 60)

    # Initialize retriever
    retriever = LegalRetriever()

    # Test question
    test_query = "What rights does a consumer have against unfair trade practices?"
    print(f"\nQuestion: \"{test_query}\"")
    print("\nSearching Qdrant for top 3 matching chunks...\n")

    results = retriever.retrieve(test_query, top_k=3)

    for i, res in enumerate(results, 1):
        print(f"--- MATCH #{i} (Similarity Score: {res['score']}) ---")
        print(f"Source Act : {res['source']}")
        print(f"Page Number: {res['page']}")
        print(f"Excerpt    : {res['text'][:250]}...")
        print()
