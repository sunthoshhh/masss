"""
A tiny in-memory vector store.

For two short PDFs we genuinely don't need FAISS, Chroma, or a hosted vector
database. A NumPy array of embeddings plus a cosine-similarity sort is fast,
dependency-light, and easy to read. If this ever needed to scale you'd swap
this file out for a real vector DB and leave the rest of the project untouched.

Embeddings are cached to disk so re-running the app doesn't re-bill you for
embedding the same unchanged documents over and over.
"""

import hashlib
import json
import pickle

import numpy as np

from . import config
from .ingest import Chunk, load_chunks


def _fingerprint(chunks: list[Chunk]) -> str:
    """A short hash of the chunk texts + model name.

    If either the documents or the embedding model change, the fingerprint
    changes and we know the cache is stale and must be rebuilt.
    """
    hasher = hashlib.sha256()
    hasher.update(config.EMBEDDING_MODEL.encode())
    for chunk in chunks:
        hasher.update(chunk.text.encode("utf-8"))
    return hasher.hexdigest()[:16]


def _embed_texts(client, texts: list[str]) -> np.ndarray:
    """Call the OpenAI embeddings endpoint and return a (n, dim) matrix.

    The API happily takes a batch, so we send everything in one request rather
    than looping one chunk at a time.
    """
    response = client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    vectors = [item.embedding for item in response.data]
    return np.array(vectors, dtype=np.float32)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise each row so a dot product gives us cosine similarity directly."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9  # avoid dividing by zero on an empty vector
    return matrix / norms


class VectorStore:
    """Holds the chunks and their embeddings, and answers nearest-neighbour queries."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        self.embeddings = _normalise(embeddings)

    @classmethod
    def build(cls, client) -> "VectorStore":
        """Load + chunk the documents and embed them, using the cache when valid."""
        chunks = load_chunks()
        fingerprint = _fingerprint(chunks)
        cache_path = config.CACHE_DIR / f"embeddings_{fingerprint}.pkl"

        # Happy path: we've embedded these exact documents before.
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                embeddings = pickle.load(f)
            return cls(chunks, embeddings)

        # Otherwise embed from scratch and write the result to the cache.
        embeddings = _embed_texts(client, [c.text for c in chunks])
        config.CACHE_DIR.mkdir(exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(embeddings, f)

        return cls(chunks, embeddings)

    def search(self, client, query: str, top_k: int) -> list[Chunk]:
        """Return the top chunks, balanced across source documents so a
        comparison question always sees both. We take the best (top_k // n)
        from each source rather than the global top_k, which stops one
        document from dominating the results."""
        query_vec = _normalise(_embed_texts(client, [query]))[0]
        scores = self.embeddings @ query_vec

        # Group chunk indices by their source document.
        sources = {}
        for i, chunk in enumerate(self.chunks):
            sources.setdefault(chunk.source, []).append(i)

        per_source = max(1, top_k // len(sources))
        picked = []
        for indices in sources.values():
            indices_sorted = sorted(indices, key=lambda i: scores[i], reverse=True)
            picked.extend(indices_sorted[:per_source])

        return [self.chunks[i] for i in picked]
