"""
Vector Store - FAISS index for fast similarity search.
"""
import faiss
import numpy as np
import os

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
INDEX_FILE = os.path.join(MODELS_DIR, "faiss_index.bin")

# Singleton index
_index = None
_dimension = 384  # all-MiniLM-L6-v2 dimension


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Build a FAISS index from embeddings.
    Uses Inner Product (IP) which equals cosine similarity when vectors are normalized.
    """
    global _index, _dimension

    _dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(_dimension)

    # Ensure embeddings are float32 and normalized
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)

    index.add(embeddings)
    _index = index

    print(f"FAISS index built: {index.ntotal} vectors, {_dimension} dimensions")
    return index


def search(query_embedding: np.ndarray, top_k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the index for top-k similar vectors.
    Returns (scores, indices) arrays.
    """
    global _index

    if _index is None:
        _index = load_index()

    if _index is None or _index.ntotal == 0:
        raise ValueError("FAISS index is empty. Please build the index first.")

    # Ensure proper shape and type
    query = query_embedding.astype(np.float32).reshape(1, -1)
    faiss.normalize_L2(query)

    # Clamp top_k to available vectors
    k = min(top_k, _index.ntotal)

    scores, indices = _index.search(query, k)
    return scores[0], indices[0]


def save_index(index: faiss.IndexFlatIP = None):
    """Save FAISS index to disk."""
    global _index
    if index is None:
        index = _index
    if index is None:
        raise ValueError("No index to save")

    os.makedirs(MODELS_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_FILE)
    print(f"FAISS index saved to {INDEX_FILE}")


def load_index() -> faiss.IndexFlatIP | None:
    """Load FAISS index from disk."""
    global _index
    if os.path.exists(INDEX_FILE):
        _index = faiss.read_index(INDEX_FILE)
        print(f"FAISS index loaded: {_index.ntotal} vectors")
        return _index
    return None


def get_index() -> faiss.IndexFlatIP | None:
    """Get the current FAISS index."""
    global _index
    if _index is None:
        _index = load_index()
    return _index


def is_index_ready() -> bool:
    """Check if the FAISS index exists and has vectors."""
    idx = get_index()
    return idx is not None and idx.ntotal > 0


def add_embeddings_to_index(new_embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """
    Dynamically add new embeddings to the live FAISS index without rebuilding.
    """
    global _index
    
    if _index is None:
        _index = load_index()
        
    if _index is None:
        return build_index(new_embeddings)
        
    # Ensure properties
    new_embeddings = new_embeddings.astype(np.float32)
    faiss.normalize_L2(new_embeddings)
    
    # Add to index
    _index.add(new_embeddings)
    print(f"Added {len(new_embeddings)} new vectors to FAISS index. New total: {_index.ntotal}")
    
    # Save the updated index automatically
    save_index()
    
    return _index

