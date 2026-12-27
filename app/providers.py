"""The two AI calls the app needs, behind small interfaces.

Embedder: text -> vector of numbers, so similar meanings end up close together.
ChatModel: prompt -> answer.

OpenAI* classes call the real API. Fake* classes run offline with no key,
so tests are fast, free and repeatable.
"""
import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...  # shape (n, dim), rows have length 1


class ChatModel(Protocol):
    def answer(self, system: str, user: str) -> str: ...


def _unit_rows(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class OpenAIEmbedder:
    def __init__(self, client, model: str, batch_size: int = 100):
        self.client, self.model, self.batch_size = client, model, batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for i in range(0, len(texts), self.batch_size):  # one request per batch, not per chunk
            resp = self.client.embeddings.create(model=self.model, input=texts[i:i + self.batch_size])
            vectors.extend(item.embedding for item in resp.data)
        return _unit_rows(np.array(vectors, dtype=np.float32))


class OpenAIChat:
    def __init__(self, client, model: str):
        self.client, self.model = client, model

    def answer(self, system: str, user: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Bag of words hashed into 1024 buckets. Shared words => similar vectors.
    Much weaker than a real model (no synonyms), but enough to test the pipeline."""

    dim = 1024

    def embed(self, texts: list[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in _WORD.findall(text.lower()):
                bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
                m[row, bucket] += 1.0
        return _unit_rows(m)


class FakeChat:
    """Returns the first sentence of source [1], cited. No model involved."""

    def answer(self, system: str, user: str) -> str:
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", user, re.S)
        if not match:
            return "I don't know based on the uploaded documents."
        first = re.split(r"(?<=[.!?])\s", match.group(1).strip(), maxsplit=1)[0]
        return f"{first} [1]"


def build_providers(settings) -> tuple[Embedder, ChatModel]:
    if settings.provider == "fake":
        return FakeEmbedder(), FakeChat()
    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("PROVIDER=openai needs OPENAI_API_KEY (see .env.example)")
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key, timeout=60)
        return OpenAIEmbedder(client, settings.embed_model), OpenAIChat(client, settings.chat_model)
    raise RuntimeError(f"Unknown PROVIDER {settings.provider!r}; use 'openai' or 'fake'")
