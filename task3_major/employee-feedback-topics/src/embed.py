

from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer

import config as C

_model = None


def get_model() -> SentenceTransformer:
    
    global _model
    if _model is None:
        _model = SentenceTransformer(C.EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    
    model = get_model()
    return model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
