"""
Central place for the few settings we actually want to tweak.

Keeping these in one spot means you don't have to go spelunking through the
code to change a model name or bump the chunk size. Everything else in the
project reads from here.
"""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
# Resolve relative to this file so the project runs from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"  # embeddings get cached here so we don't pay twice

# The two source documents. The "label" is what shows up in citations,
# so keep it short and recognisable.
DOCUMENTS = [
    {"label": "Swiss", "path": DATA_DIR / "swiss_dormant_assets.pdf"},
    {"label": "UK", "path": DATA_DIR / "uk_dormant_assets.pdf"},
]

# --- Models ------------------------------------------------------------------
# Both are OpenAI defaults. gpt-4o-mini is cheap and more than good enough for
# this kind of grounded Q&A; swap for "gpt-4o" if you want a bit more headroom.
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.5-flash"

# --- Chunking ----------------------------------------------------------------
# These documents are short, so we don't need anything fancy. We split each
# page into overlapping windows of roughly this many characters. The overlap
# stops us from cutting a sentence clean in half at a chunk boundary.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150

# --- Retrieval ---------------------------------------------------------------
# How many chunks to feed the model as context. Higher = more recall but more
# noise (and more tokens). 6 is a comfortable middle for two small documents.
TOP_K = 6

# We keep generation as close to deterministic as the API allows. For a
# fact-grounded task you don't want the model getting "creative".
TEMPERATURE = 0.0
