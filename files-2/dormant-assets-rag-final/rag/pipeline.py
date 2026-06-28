"""
The RAG pipeline, plus the command-line entry point.

The top half is the engine: retrieve relevant chunks, then generate a grounded
answer. The bottom half (under `if __name__ == "__main__"`) is the CLI wrapper
around it — reading the API key, parsing arguments, printing results.

They live in one file by choice. The engine still doesn't depend on the CLI:
you can `from rag import RAGPipeline` and use it from a notebook, a web app, or
a test, and never touch the command-line code below.

Run it as a module so the package-relative imports resolve:

    python -m rag.pipeline            # answer the default Swiss-vs-UK question
    python -m rag.pipeline --chat     # interactive Q&A
    python -m rag.pipeline "your own question here"
"""

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from . import config, prompts
from .ingest import Chunk
from .store import VectorStore


@dataclass
class Answer:
    """What we hand back to the caller: the text plus the chunks we relied on."""
    text: str
    sources: list[Chunk]


class RAGPipeline:
    def __init__(self, client: OpenAI, store: VectorStore):
        self.client = client
        self.store = store

    @classmethod
    def from_documents(cls, client: OpenAI) -> "RAGPipeline":
        """Convenience constructor that builds the vector store for you."""
        store = VectorStore.build(client)
        return cls(client, store)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        """Answer a question grounded in the retrieved document chunks."""
        top_k = top_k or config.TOP_K

        # 1. Retrieve the most relevant passages.
        retrieved = self.store.search(self.client, question, top_k)
        context_blocks = [chunk.as_context_block() for chunk in retrieved]

        # 2. Build the messages. The system prompt does the heavy lifting on
        #    grounding; the user message carries the context + the question.
        messages = [
            {"role": "system", "content": prompts.SYSTEM_PROMPT},
            {"role": "user", "content": prompts.build_user_message(question, context_blocks)},
        ]

        # 3. Generate. Temperature is pinned low in config for repeatable,
        #    fact-focused answers.
        response = self.client.chat.completions.create(
            model=config.CHAT_MODEL,
            messages=messages,
            temperature=config.TEMPERATURE,
        )

        return Answer(text=response.choices[0].message.content, sources=retrieved)


# ---------------------------------------------------------------------------
# Command-line interface
#
# Everything below is just the "run it from a terminal" wrapper. It reads the
# key, parses arguments, and prints things. None of the logic above depends on
# any of it.
# ---------------------------------------------------------------------------

# The question the assessment specifically asks for. Used as the default run.
DEFAULT_QUESTION = (
    "What are the main differences between the Swiss and UK approaches to "
    "dormant assets? Cover when assets become dormant, what happens to them "
    "over time, and how owners or heirs can reclaim them."
)


def get_client() -> OpenAI:
    """Build the OpenAI client, reading the key from the environment / .env file."""
    load_dotenv()  # pulls OPENAI_API_KEY out of a local .env if present
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("sk-REPLACE"):
        sys.exit(
            "No OpenAI API key found.\n"
            "Copy .env.example to .env and paste your key into OPENAI_API_KEY."
        )
    return OpenAI(
        api_key=api_key,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )


def print_answer(answer: Answer) -> None:
    """Pretty-print the answer and the underlying sources."""
    print("\n" + "=" * 70)
    print(answer.text)
    print("=" * 70)

    # Show which passages backed the answer, de-duplicated by page.
    seen = set()
    print("\nRetrieved from:")
    for chunk in answer.sources:
        key = (chunk.source, chunk.page)
        if key not in seen:
            seen.add(key)
            print(f"  - {chunk.citation}")
    print()


def chat_loop(pipeline: "RAGPipeline") -> None:
    """Simple REPL so you can interrogate the documents interactively."""
    print("Ask a question about the Swiss / UK dormant-assets documents.")
    print("Press Enter on an empty line (or Ctrl-C) to quit.\n")
    while True:
        try:
            question = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        print_answer(pipeline.answer(question))


def main() -> None:
    client = get_client()

    # Building the pipeline embeds the documents (or loads them from cache).
    print("Indexing documents...")
    pipeline = RAGPipeline.from_documents(client)

    args = sys.argv[1:]
    if args and args[0] == "--chat":
        chat_loop(pipeline)
    elif args:
        # Treat any other arguments as a one-off question.
        question = " ".join(args)
        print_answer(pipeline.answer(question))
    else:
        print(f"\nQuestion: {DEFAULT_QUESTION}")
        print_answer(pipeline.answer(DEFAULT_QUESTION))


if __name__ == "__main__":
    main()
