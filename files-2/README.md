# Dormant Assets RAG (Statement 3 – GenAI)

A small retrieval-augmented generation (RAG) system that answers questions
about two official documents on dormant assets — one from **Switzerland**
(Swiss Bankers Association) and one from the **UK** (HM Treasury review of the
Dormant Bank and Building Society Accounts Act 2008) — and, in particular,
explains the **differences between the two regimes**.

The whole point of the design is to answer **only** from the source documents,
to **say so when the documents don't cover something**, and to **cite where
each fact came from**. Those three properties are what keep it from
hallucinating.

---

## How it works

```
PDFs ──▶ ingest (extract + chunk) ──▶ embed ──▶ vector store
                                                     │
                            question ──▶ retrieve top-k chunks
                                                     │
        system prompt + retrieved context ──▶ OpenAI chat ──▶ grounded answer
```

1. **Ingest** (`rag/ingest.py`) — read each PDF page by page with `pypdf`, then
   split each page into overlapping character windows. Every chunk remembers
   which document and page it came from, which is what makes citations possible.
2. **Embed + store** (`rag/store.py`) — embed every chunk with OpenAI
   `text-embedding-3-small` and keep them in a small in-memory NumPy matrix.
   Embeddings are cached to `.cache/` so you only pay for them once.
3. **Retrieve** — embed the question, rank chunks by cosine similarity, take the
   top *k*.
4. **Generate** (`rag/pipeline.py`) — hand the retrieved chunks to
   `gpt-4o-mini` under a strict system prompt (`rag/prompts.py`) that forbids
   outside knowledge and requires inline `[Source, p.N]` citations.

### Why these choices

- **In-memory NumPy store instead of a vector database.** Two short PDFs don't
  justify FAISS/Chroma/Pinecone. The store is one small file and trivial to
  reason about; swap it for a real vector DB if the corpus ever grows.
- **Character-window chunking instead of token-aware splitting.** Simpler, fewer
  dependencies, and perfectly adequate for short prose documents.
- **Temperature 0.** This is a fact-extraction task, not a creative one.

---

## Setup

Requires Python 3.10+.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your OpenAI key
cp .env.example .env
#   then edit .env and paste your key into OPENAI_API_KEY

# 3. Make sure the two PDFs are in data/ (they ship with this repo):
#      data/swiss_dormant_assets.pdf
#      data/uk_dormant_assets.pdf
```

## Usage

```bash
# Answer the assessment's headline question (Swiss vs UK differences):
python -m rag.pipeline

# Ask your own one-off question:
python -m rag.pipeline "How long before assets are published in Switzerland?"

# Interactive mode:
python -m rag.pipeline --chat
```

The first run embeds the documents (a few seconds and a few cents). Subsequent
runs reuse the cached embeddings in `.cache/`.

---

## How hallucination is controlled

No single trick eliminates hallucination; it's layered:

| Layer | What it does |
|-------|--------------|
| Retrieval | The model only ever sees passages actually pulled from the PDFs. |
| System prompt | Explicitly forbids outside knowledge and demands citations. |
| Escape hatch | The prompt tells the model to say "the documents don't cover this" rather than guess — models hallucinate most when they feel forced to answer. |
| Temperature 0 | Removes sampling randomness, so answers stay tied to the evidence. |
| Visible sources | Every run prints the chunks it relied on, so a human can verify each claim against the original page. |

It's worth being honest: this **reduces** hallucination substantially but cannot
**guarantee** zero. If the PDF text extraction garbles a number, or a passage is
ambiguous, the model can still misread it. The citation output is there precisely
so a reviewer can catch that.

---

## Free models vs. paid API (the assessment's two routes)

The assessment asks to either use a **free** model (e.g. the ChatGPT free plan)
and note the limitations, or explain how a **paid third-party API** would be
used. This project takes the **paid-API** route (OpenAI); here's the reasoning.

**Limitations of the free ChatGPT-web route for this task:**
- *No programmatic access.* You'd be pasting PDF text into a chat box by hand —
  not reproducible, not automatable, and impossible to wire into a pipeline.
- *Context limits + manual chunking.* Long documents have to be trimmed by hand
  to fit, and you can't systematically retrieve only the relevant passages.
- *No embeddings.* The free web UI doesn't expose an embeddings endpoint, so
  proper semantic retrieval (the core of RAG) isn't available — you're relying
  on whatever you manually paste.
- *Weaker grounding controls.* You can't pin temperature or enforce a system
  prompt as cleanly as via the API, so answers drift more easily.
- *Harder to cite.* Without structured chunk metadata, source attribution
  becomes guesswork.

**How the paid API addresses each of those** (what this code does):
- Programmatic, reproducible runs from the command line.
- An embeddings model (`text-embedding-3-small`) for real semantic retrieval, so
  only the relevant passages reach the model.
- A pinned system prompt + `temperature=0` for tight grounding.
- Chunk-level `[Source, p.N]` metadata that flows straight into citations.

If a **fully managed** option were preferred over building retrieval ourselves,
the same idea maps onto OpenAI's hosted file-search / Assistants tooling or a
managed vector DB (Pinecone, Weaviate) — the trade-off being less control over
chunking and retrieval in exchange for less code to maintain.

---

## Project layout

```
dormant-assets-rag/
├── data/                 # the two source PDFs
├── rag/
│   ├── config.py         # models, paths, chunking + retrieval settings
│   ├── prompts.py        # the anti-hallucination system prompt
│   ├── ingest.py         # PDF -> citable text chunks
│   ├── store.py          # embeddings + cosine-similarity retrieval
│   └── pipeline.py       # retrieve -> generate, and the CLI entry point
├── requirements.txt
├── .env.example          # placeholder for OPENAI_API_KEY
└── .gitignore
```
