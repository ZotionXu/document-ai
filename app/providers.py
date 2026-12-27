"""The two AI calls the app needs, behind small interfaces.

Embedder: text -> vector of numbers, so similar meanings end up close together.
ChatModel: prompt -> answer.

OpenAI* classes call the real API. Fake* classes run offline with no key,
so tests are fast, free and repeatable.
"""
import hashlib
import json
import re
from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...  # shape (n, dim), rows have length 1


@dataclass
class TextDelta:
    """A few characters of the answer, sent as soon as the model produces them."""
    text: str


@dataclass
class ToolCall:
    """The model asks us to run one of our tools with these arguments."""
    id: str
    name: str
    arguments: dict


class ChatModel(Protocol):
    def answer(self, system: str, user: str) -> str: ...

    # One model turn, streamed: TextDelta pieces, and/or ToolCall requests at the end.
    def stream(self, messages: list[dict], tools: list[dict]) -> Iterator[TextDelta | ToolCall]: ...


class ProviderError(RuntimeError):
    """The AI service failed. The message says why in plain words, for the API response."""


def _explain(e: Exception, what: str) -> ProviderError:
    import openai

    if isinstance(e, openai.AuthenticationError):
        msg = "OpenAI rejected the API key (401). Check OPENAI_API_KEY."
    elif isinstance(e, openai.PermissionDeniedError):
        msg = f"OpenAI refused the request (403): {e.message}"
    elif isinstance(e, openai.NotFoundError):
        msg = f"OpenAI says the {what} model doesn't exist or isn't available to you (404): {e.message}"
    elif isinstance(e, openai.RateLimitError):
        msg = f"OpenAI rate limit or no credit left (429): {e.message}"
    elif isinstance(e, openai.APITimeoutError):
        msg = "OpenAI didn't answer in time. Check your network or VPN."
    elif isinstance(e, openai.APIConnectionError):
        msg = "Can't reach OpenAI from this computer. Check your network or VPN."
    elif isinstance(e, openai.APIStatusError):
        msg = f"OpenAI returned an error ({e.status_code}): {e.message}"
    else:
        msg = f"OpenAI call failed: {type(e).__name__}: {e}"
    return ProviderError(f"{what.capitalize()} step failed. {msg}")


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
            try:
                resp = self.client.embeddings.create(model=self.model, input=texts[i:i + self.batch_size])
            except Exception as e:
                raise _explain(e, "embedding") from e
            vectors.extend(item.embedding for item in resp.data)
        return _unit_rows(np.array(vectors, dtype=np.float32))


class OpenAIChat:
    def __init__(self, client, model: str, reasoning_effort: str = ""):
        self.client, self.model, self.reasoning_effort = client, model, reasoning_effort

    def _extra(self) -> dict:
        # Newer OpenAI models "think" before answering. For short grounded answers we skip
        # that ("none"): faster, cheaper, and Chat Completions only allows tool calling
        # on those models with reasoning_effort="none".
        return {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

    def answer(self, system: str, user: str) -> str:
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **self._extra(),
            )
        except Exception as e:
            raise _explain(e, "chat") from e
        return resp.choices[0].message.content or ""

    def stream(self, messages, tools):
        kwargs = dict(model=self.model, messages=messages, stream=True, **self._extra())
        if tools:
            kwargs["tools"] = tools
        # Tool calls also arrive in pieces: the name first, then the JSON arguments
        # a few characters at a time. Collect them by index and emit when the turn ends.
        pending: dict[int, dict] = {}
        try:
            chunks = self.client.chat.completions.create(**kwargs)
        except Exception as e:
            raise _explain(e, "chat") from e
        for chunk in chunks:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                yield TextDelta(delta.content)
            for tc in delta.tool_calls or []:
                slot = pending.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    slot["args"] += tc.function.arguments
        for i in sorted(pending):
            slot = pending[i]
            try:
                args = json.loads(slot["args"] or "{}")
            except json.JSONDecodeError:
                args = {"_invalid_json": slot["args"]}
            yield ToolCall(slot["id"], slot["name"], args)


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


WEB_WORDS = {"latest", "today", "news", "current", "now", "weather", "price"}


class FakeChat:
    """Stands in for the model, offline. /api/ask: returns the first sentence of source [1].
    /api/chat: first turn calls a tool (web_search if the question sounds like news and
    the tool exists, else search_documents); next turn answers from source [1], word by word."""

    def answer(self, system: str, user: str) -> str:
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", user, re.S)
        if not match:
            return "I don't know based on the uploaded documents."
        first = re.split(r"(?<=[.!?])\s", match.group(1).strip(), maxsplit=1)[0]
        return f"{first} [1]"

    def stream(self, messages, tools):
        names = {t["function"]["name"] for t in tools}
        last = messages[-1]
        if last["role"] == "user" and names:
            question = last["content"]
            words = set(_WORD.findall(question.lower()))
            tool = "web_search" if words & WEB_WORDS and "web_search" in names else "search_documents"
            yield ToolCall("call_1", tool, {"query": question})
            return
        tool_texts = [m["content"] for m in messages if m["role"] == "tool"]
        match = re.search(r"\[1\][^\n]*\n(.+?)(?:\n\n|\Z)", "\n\n".join(tool_texts), re.S)
        if not match:
            text = "I don't know based on the uploaded documents."
        else:
            first = re.split(r"(?<=[.!?])\s", match.group(1).strip(), maxsplit=1)[0]
            text = f"{first} [1]"
        for word in re.findall(r"\S+\s*", text):
            yield TextDelta(word)


def build_providers(settings) -> tuple[Embedder, ChatModel]:
    if settings.provider == "fake":
        return FakeEmbedder(), FakeChat()
    if settings.provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError("PROVIDER=openai needs OPENAI_API_KEY (see .env.example)")
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key, timeout=60)
        return (OpenAIEmbedder(client, settings.embed_model),
                OpenAIChat(client, settings.chat_model, settings.reasoning_effort))
    raise RuntimeError(f"Unknown PROVIDER {settings.provider!r}; use 'openai' or 'fake'")
