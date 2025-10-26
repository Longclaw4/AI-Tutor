"""
Embedding store: create embeddings with SentenceTransformers and store in a FAISS index.
Returns (index, model, text_chunks).
"""

from typing import List, Tuple, Any
import os

# Avoid importing TensorFlow/Keras through transformers; use PyTorch-only path.
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import faiss  # type: ignore
import numpy as np


def build_faiss_index(text_chunks: List[str], model_name: str = "all-MiniLM-L6-v2") -> Tuple[faiss.Index, Any, List[str]]:
    """Embed text chunks and store them in a FAISS index (cosine similarity).

    Args:
        text_chunks: List of text segments to embed.
        model_name: SentenceTransformers model name.

    Returns:
        A tuple of (faiss_index, embedding_model, text_chunks).
    """
    # Lazy import to speed up app start and avoid global import side-effects
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)

    # Normalize embeddings to use inner product as cosine similarity
    embeddings = model.encode(text_chunks, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    if embeddings.ndim != 2:
        embeddings = np.atleast_2d(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings.astype(np.float32))

    return index, model, text_chunks


