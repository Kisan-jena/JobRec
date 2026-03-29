"""
Embeddings Engine - Generates text embeddings using Sentence Transformers.
"""
import numpy as np
import os
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"  # 384-dim, fast, free
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# Singleton model instance
_model = None


def get_model() -> SentenceTransformer:
    """Get or initialize the sentence transformer model."""
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}...")
        _model = SentenceTransformer(MODEL_NAME)
        print("Embedding model loaded successfully!")
    return _model


def encode_text(text: str) -> np.ndarray:
    """Encode a single text into an embedding vector."""
    model = get_model()
    embedding = model.encode(text, normalize_embeddings=True, show_progress_bar=False)
    return embedding.astype(np.float32)


def encode_batch(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode a batch of texts into embedding vectors."""
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return embeddings.astype(np.float32)


def save_embeddings(embeddings: np.ndarray, filename: str = "job_embeddings.npy"):
    """Save embeddings to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    np.save(path, embeddings)
    print(f"Saved embeddings to {path} (shape: {embeddings.shape})")


def load_embeddings(filename: str = "job_embeddings.npy") -> np.ndarray | None:
    """Load embeddings from disk."""
    path = os.path.join(MODELS_DIR, filename)
    if os.path.exists(path):
        embeddings = np.load(path)
        print(f"Loaded embeddings from {path} (shape: {embeddings.shape})")
        return embeddings
    return None
