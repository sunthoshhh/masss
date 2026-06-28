"""Dormant-assets RAG: grounded Q&A over the Swiss and UK dormant-assets documents.

`from rag import RAGPipeline` works as you'd expect. We load it lazily (PEP 562)
rather than importing it at the top, so that running the CLI with
`python -m rag.pipeline` doesn't import the module twice and warn about it.
"""


def __getattr__(name):
    # Imported on first access instead of at package load time.
    if name in {"RAGPipeline", "Answer"}:
        from .pipeline import RAGPipeline, Answer
        return {"RAGPipeline": RAGPipeline, "Answer": Answer}[name]
    if name == "VectorStore":
        from .store import VectorStore
        return VectorStore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["RAGPipeline", "Answer", "VectorStore"]
