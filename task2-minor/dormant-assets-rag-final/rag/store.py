
import hashlib
import json
import pickle

import numpy as np

from . import config
from .ingest import Chunk, load_chunks


def _fingerprint(chunks: list[Chunk]) -> str:
    
    hasher = hashlib.sha256()
    hasher.update(config.EMBEDDING_MODEL.encode())
    for chunk in chunks:
        hasher.update(chunk.text.encode("utf-8"))
    return hasher.hexdigest()[:16]


def _embed_texts(client, texts: list[str]) -> np.ndarray:
    
    response = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in response.data]
    return np.array(vectors, dtype=np.float32)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9  # avoid dividing by zero on an empty vector
    return matrix / norms


class VectorStore:
    

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = _normalise(embeddings)

    @classmethod
    def build(cls, client) -> "VectorStore":
        
        chunks = load_chunks()
        fingerprint = _fingerprint(chunks)
        cache_path = config.CACHE_DIR / f"embeddings_{fingerprint}.pkl"

        
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                embeddings = pickle.load(f)
            return cls(chunks, embeddings)

        
        embeddings = _embed_texts(client, [c.text for c in chunks])
        config.CACHE_DIR.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(embeddings, f)

        return cls(chunks, embeddings)

    def search(self, client, query: str, top_k: int) -> list[Chunk]:
        
        query_vec = _normalise(_embed_texts(client, [query]))[0]
        scores = self.embeddings @ query_vec

        sources = {}
        for i, chunk in enumerate(self.chunks):
            sources.setdefault(chunk.source, []).append(i)

        per_source = max(1, top_k // len(sources))
        picked = []
        for indices in sources.values():
            indices_sorted = sorted(indices, key=lambda i: scores[i], reverse=True)
            picked.extend(indices_sorted[:per_source])

        return [self.chunks[i] for i in picked]
