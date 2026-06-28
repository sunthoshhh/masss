"""
Turn the PDFs into a flat list of small, citable text chunks.

We keep track of which document and which page each chunk came from, because
that metadata is what lets us cite sources later. Without it the model can
quote the documents but can't tell you *where* it found something.
"""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from . import config


@dataclass
class Chunk:
    """A single retrievable piece of text plus where it came from."""
    text: str
    source: str   # e.g. "Swiss" or "UK"
    page: int     # 1-indexed, matching how a human would refer to the PDF

    @property
    def citation(self) -> str:
        """The tag the model is told to cite with, e.g. "[Swiss, p.2]"."""
        return f"[{self.source}, p.{self.page}]"

    def as_context_block(self) -> str:
        """How this chunk is presented to the model in the prompt."""
        return f"{self.citation}\n{self.text}"


def _read_pages(pdf_path: Path) -> list[str]:
    """Pull the raw text out of each page of a PDF.

    pypdf's extraction isn't perfect on heavily-formatted PDFs, but these
    documents are mostly plain prose so it does a decent job. We strip empty
    pages (cover pages, blank separators) since they only add noise.
    """
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text.strip())
    return pages


def _chunk_page(text: str, size: int, overlap: int) -> list[str]:
    """Slide a window over a page's text, with a little overlap between windows.

    This is intentionally simple character-based chunking. For short documents
    it works fine and it's easy to reason about. If these grew into hundreds of
    pages you'd probably want sentence-aware splitting instead.
    """
    if not text:
        return []

    chunks = []
    start = 0
    step = size - overlap  # how far we advance each time

    while start < len(text):
        window = text[start : start + size].strip()
        if window:
            chunks.append(window)
        start += step

    return chunks


def load_chunks() -> list[Chunk]:
    """Read every configured document and return all chunks across all of them."""
    all_chunks: list[Chunk] = []

    for doc in config.DOCUMENTS:
        label, path = doc["label"], doc["path"]
        if not path.exists():
            raise FileNotFoundError(
                f"Expected '{label}' document at {path}. "
                "Did you place the PDFs in the data/ folder?"
            )

        pages = _read_pages(path)
        for page_number, page_text in enumerate(pages, start=1):
            for piece in _chunk_page(page_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP):
                all_chunks.append(Chunk(text=piece, source=label, page=page_number))

    if not all_chunks:
        raise ValueError("No text could be extracted from the documents.")

    return all_chunks
