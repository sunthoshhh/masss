"""
Entry point for the dormant-assets RAG.

Run it with no arguments to answer the assessment's headline question
("what are the differences between the Swiss and UK acts?"). Pass --chat to
drop into an interactive loop and ask your own questions.

    python main.py            # answer the default comparison question
    python main.py --chat     # interactive Q&A
    python main.py "your own question here"
"""

import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from rag import RAGPipeline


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
    return OpenAI(api_key=api_key)


def print_answer(answer) -> None:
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


def chat_loop(pipeline: RAGPipeline) -> None:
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
