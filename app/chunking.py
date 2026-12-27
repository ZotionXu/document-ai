"""Split pages into overlapping chunks.

Why chunk at all? A model can only read so much at once, and a small focused
piece matches a question better than a whole document does.
Why overlap? A sentence that falls on a boundary still appears whole in one chunk.
"""
import re
from dataclasses import dataclass

from .parsing import Page


@dataclass
class Chunk:
    page: int
    text: str


def _normalize(text: str) -> str:
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _cut_point(text: str, start: int, end: int) -> int:
    """Prefer to end a chunk at a paragraph, then a sentence, then a space."""
    if end >= len(text):
        return len(text)
    window = text[start:end]
    for sep in ("\n\n", ". ", "\n", " "):
        pos = window.rfind(sep)
        if pos > len(window) // 2:  # don't make tiny chunks
            return start + pos + len(sep)
    return end


def chunk_pages(pages: list[Page], size: int = 800, overlap: int = 150) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks: list[Chunk] = []
    for page in pages:
        text = _normalize(page.text)
        start = 0
        while start < len(text):
            end = _cut_point(text, start, start + size)
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(page.number, piece))
            if end >= len(text):
                break
            back = end - overlap
            # Start the next chunk at a sentence if one begins inside the overlap, else at a word.
            for sep in ("\n", ". ", " "):
                pos = text.find(sep, back, end - 1)
                if pos != -1:
                    back = pos + len(sep)
                    break
            start = max(back, start + 1)  # always move forward
    return chunks
