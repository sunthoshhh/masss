
A small retrieval-augmented generation (RAG) system that answers questions about
two official dormant-assets documents — one **Swiss** (Swiss Bankers Association)
and one **UK** (HM Treasury review of the Dormant Bank and Building Society
Accounts Act 2008) — and explains the **differences between the two regimes**.

It answers **only** from the source PDFs, **says so when they don't cover
something**, and **cites where every fact came from**.

## Provider note

The code is built on the **OpenAI Python library**, but runs against the **free
Google Gemini API** (Gemini exposes an OpenAI-compatible endpoint, so the same
client works by just changing the base URL and model names). We started on paid
OpenAI but switched to Gemini's free tier — no credit card, no
`insufficient_quota` billing errors. To run on paid OpenAI instead, leave
`API_BASE_URL` unset in `.env` and the code falls back to OpenAI defaults;
nothing else changes.

## The files in `rag/`

- **`config.py`** — all the settings in one place: which models/endpoint to use
  (read from `.env`), chunk size, how many chunks to retrieve, temperature.
- **`ingest.py`** — reads each PDF page by page and splits it into overlapping
  text chunks, tagging each with its document and page number (this tag is what
  makes citations possible).
- **`store.py`** — embeds the chunks and does the retrieval: given a question, it
  finds the most similar chunks by cosine similarity. Embeddings are cached to
  `.cache/` so repeat runs don't re-embed. Retrieval is **balanced across both
  documents** so a comparison question always sees Swiss *and* UK passages.
- **`prompts.py`** — the system prompt that enforces grounding (answer only from
  context, cite sources, admit when something isn't covered).
- **`pipeline.py`** — ties it together (retrieve -> build prompt -> generate) and
  is also the command-line entry point.

## Why it doesn't hallucinate, and how citations work

Hallucination is controlled in layers: the model only ever sees passages
**retrieved from the PDFs**, the **system prompt** forbids outside knowledge and
gives it an explicit escape hatch ("the documents don't cover this") so it isn't
forced to guess, and **temperature 0** keeps answers tied to the evidence.

Citations work because every chunk carries its source and page from the ingest
step, formatted as a tag like `[Swiss, p.2]`. Those tagged chunks are placed in
the prompt, the model is told to cite using them inline, and each run also prints
the chunks it actually used — so any claim can be checked against the original
page. This **reduces** hallucination heavily but can't **guarantee** zero, which
is exactly why the sources are shown.

## Setup

Requires Python 3.10+. Get a free Gemini key at
<https://aistudio.google.com/apikey> (sign in, "Create API key", no card).

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env (see below)
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env      # then edit .env (see below)
```
If PowerShell blocks activation, run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

In `.env`, use the free Gemini setup:
```
OPENAI_API_KEY=AIza_your_gemini_key_here
API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
CHAT_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=gemini-embedding-001
```

## Usage

macOS/Linux use `python3`, Windows use `python`:
```bash
python3 -m rag.pipeline                        # Swiss-vs-UK comparison (default)
python3 -m rag.pipeline "your question here"   # one-off question
python3 -m rag.pipeline --chat                 # interactive
```

## Project layout

```
dormant-assets-rag/
├── data/                 # the two source PDFs
├── rag/
│   ├── config.py         # settings: provider/models, chunking, retrieval
│   ├── prompts.py        # the anti-hallucination system prompt
│   ├── ingest.py         # PDF -> citable text chunks
│   ├── store.py          # embeddings + balanced retrieval
│   └── pipeline.py       # retrieve -> generate, and the CLI entry point
├── requirements.txt
├── .env.example          # key + provider settings (gitignored once copied to .env)
└── .gitignore
```
