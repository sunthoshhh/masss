"""Encode feedback text into BERT sentence embeddings.

This is the "use BERT to encode" stage. We use a Sentence-BERT model
(all-MiniLM-L6-v2) which is a BERT encoder fine-tuned with a pooling layer so
that a whole response maps to a single fixed-length vector whose cosine
distance reflects semantic similarity. Those vectors are what every downstream
"layer on top" (clustering + classifier) operates on.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

import config as C

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Load the model once and cache it (weights download on first call)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(C.EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """Return an (n, dim) float32 array of L2-normalised embeddings."""
    model = get_model()
    return model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,   # so cosine == dot product downstream
        convert_to_numpy=True,
    )
