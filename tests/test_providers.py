from types import SimpleNamespace

import numpy as np

from app.providers import FakeEmbedder, OpenAIChat, OpenAIEmbedder


class FakeOpenAIClient:
    """Stands in for openai.OpenAI so we can check how we call it, offline."""

    def __init__(self):
        self.embed_calls = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.chat_kwargs = None

    def _embed(self, model, input):
        self.embed_calls.append(len(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in input])

    def _chat(self, **kwargs):
        self.chat_kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Answer [1]"))])


def test_openai_embedder_batches_and_normalizes():
    client = FakeOpenAIClient()
    vecs = OpenAIEmbedder(client, "m", batch_size=100).embed(["x"] * 250)
    assert client.embed_calls == [100, 100, 50]  # 3 requests, not 250
    assert vecs.shape == (250, 2)
    assert np.allclose(vecs[0], [0.6, 0.8])      # length 1


def test_openai_chat_sends_system_and_user_messages():
    client = FakeOpenAIClient()
    out = OpenAIChat(client, "m").answer("sys", "usr")
    assert out == "Answer [1]"
    assert [m["role"] for m in client.chat_kwargs["messages"]] == ["system", "user"]


def test_fake_embedder_similar_text_scores_higher():
    e = FakeEmbedder()
    q, near, far = e.embed(["laptop replaced", "laptops are replaced every 3 years", "meal limit per day"])
    assert q @ near > q @ far


def test_reasoning_effort_is_sent_only_when_set():
    client = FakeOpenAIClient()
    OpenAIChat(client, "m", reasoning_effort="none").answer("s", "u")
    assert client.chat_kwargs["reasoning_effort"] == "none"
    OpenAIChat(client, "m").answer("s", "u")
    assert "reasoning_effort" not in client.chat_kwargs
