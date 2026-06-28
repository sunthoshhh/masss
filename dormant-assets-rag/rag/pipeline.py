"""
The RAG pipeline itself: retrieve, then generate.

This is the part most people picture when they say "RAG". Everything upstream
(ingest, store) exists to make this step's job easy: find the right passages,
hand them to the model, and let a strict system prompt keep it honest.
"""

from dataclasses import dataclass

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
