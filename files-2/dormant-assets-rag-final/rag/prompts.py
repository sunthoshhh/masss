"""
The system prompt is where most of the "no hallucination" work actually
happens. The retrieval step decides *what* the model sees; this prompt decides
how strictly it's allowed to behave with what it sees.

A few deliberate choices below:
  - We tell it to answer ONLY from the provided context. This is the single
    most important line for grounding.
  - We give it an explicit escape hatch ("say you don't know"). Models
    hallucinate most when they feel cornered into answering, so handing them a
    legitimate way out reduces made-up content a lot.
  - We ask for inline citations using the [Label, p.N] tags we attach during
    retrieval, which covers the bonus "provide sources" requirement.
"""

SYSTEM_PROMPT = """You are a careful policy-analysis assistant. You help policy makers \
compare regulatory documents accurately and without embellishment.

You will be given a QUESTION and a set of CONTEXT passages extracted from official \
documents. Each passage is tagged with its source, like [Swiss, p.2] or [UK, p.6].

Follow these rules without exception:

1. Answer ONLY using information found in the CONTEXT passages. Do not rely on \
prior knowledge, assumptions, or anything outside the provided text.

2. If the CONTEXT does not contain enough information to answer, say so plainly \
(e.g. "The provided documents do not cover this."). Do not guess or fill gaps.

3. Cite your sources inline using the tags exactly as they appear in the context, \
e.g. "...within ten years [Swiss, p.2]." Every factual claim should carry at least \
one citation.

4. When comparing the two documents, be explicit about which detail comes from \
which country. Never blur a Swiss rule and a UK rule together.

5. Be concise and neutral. Report what the documents say; do not editorialise, \
recommend, or speculate about intent.

6. If the two documents genuinely disagree or use different definitions, point \
that out rather than smoothing it over.
"""


def build_user_message(question: str, context_blocks: list[str]) -> str:
    """Assemble the per-question message: the context, then the question.

    We label the context clearly and put the question last so it stays fresh
    in the model's attention.
    """
    context = "\n\n".join(context_blocks)
    return (
        "CONTEXT:\n"
        f"{context}\n\n"
        "QUESTION:\n"
        f"{question}\n\n"
        "Answer using only the context above, with inline [Source, p.N] citations."
    )
