"""Retrieval-augmented generation (RAG): find the relevant chunks, then let the
model answer from those chunks only, citing them as [1], [2], ...
Each step is timed, so we can report real seconds per answer."""
import re
import time
from dataclasses import dataclass, field

from .store import Hit

SYSTEM_PROMPT = (
    "You answer questions using only the numbered sources provided. "
    "Cite every fact with its source number in square brackets, like [1] or [2]. "
    "If the sources do not contain the answer, say you don't know based on the uploaded documents. "
    "Do not use outside knowledge. Keep the answer short."
)

@dataclass
class Answer:
    answer: str
    sources: list[dict]
    timings_ms: dict = field(default_factory=dict)


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    blocks = [f"[{i}] {h.filename}, page {h.page}\n{h.text}" for i, h in enumerate(hits, start=1)]
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def cited_numbers(text: str, n_sources: int) -> list[int]:
    nums = {int(m) for m in re.findall(r"\[(\d+)\]", text)}
    return sorted(n for n in nums if 1 <= n <= n_sources)


def answer_question(question, store, embedder, chat, top_k, document_ids=None, min_score=0.0) -> Answer:
    t0 = time.perf_counter()
    qvec = embedder.embed([question])[0]
    t1 = time.perf_counter()
    hits = [h for h in store.search(qvec, top_k, document_ids) if h.score > min_score]
    t2 = time.perf_counter()
    if not hits:
        # Nothing relevant: skip the model call entirely (saves time and money, avoids made-up answers).
        text = "I don't know based on the uploaded documents."
    else:
        text = chat.answer(SYSTEM_PROMPT, build_user_prompt(question, hits))
    t3 = time.perf_counter()

    used = set(cited_numbers(text, len(hits)))
    sources = [
        dict(number=i, document_id=h.document_id, filename=h.filename, page=h.page,
             score=round(h.score, 4), cited=i in used, text=h.text)
        for i, h in enumerate(hits, start=1)
    ]
    ms = lambda a, b: round((b - a) * 1000, 1)
    return Answer(text, sources, dict(embed=ms(t0, t1), search=ms(t1, t2), llm=ms(t2, t3), total=ms(t0, t3)))
