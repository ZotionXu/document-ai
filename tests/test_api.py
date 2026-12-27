from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.helpers import make_pdf

SAMPLE = Path(__file__).parent.parent / "samples" / "northwind-handbook.md"


@pytest.fixture
def client(tmp_path):
    settings = Settings(provider="fake", openai_api_key=None, chat_model="", embed_model="",
                        data_dir=tmp_path, chunk_size=300, chunk_overlap=50, min_score=0.1)
    with TestClient(create_app(settings)) as c:
        yield c


def upload(client, name, data):
    return client.post("/api/documents", files={"file": (name, data)})


def test_upload_and_list(client):
    r = upload(client, "handbook.md", SAMPLE.read_bytes())
    assert r.status_code == 201
    body = r.json()
    assert body["pages"] == 1 and body["chunks"] >= 3
    listed = client.get("/api/documents").json()
    assert [d["filename"] for d in listed] == ["handbook.md"]
    assert listed[0]["chunks"] == body["chunks"]


def test_ask_finds_the_right_section_and_cites_it(client):
    upload(client, "handbook.md", SAMPLE.read_bytes())
    r = client.post("/api/ask", json={"question": "How many days of paid time off per year?"})
    assert r.status_code == 200
    body = r.json()
    top = body["sources"][0]
    assert "20 days of paid time off" in top["text"]
    assert top["cited"] is True
    assert "[1]" in body["answer"]
    assert set(body["timings_ms"]) == {"embed", "search", "llm", "total"}


def test_unrelated_question_skips_the_model(client):
    upload(client, "handbook.md", SAMPLE.read_bytes())
    r = client.post("/api/ask", json={"question": "zebra quantum volcano"})
    body = r.json()
    assert body["sources"] == []
    assert "don't know" in body["answer"]


def test_ask_with_no_documents(client):
    r = client.post("/api/ask", json={"question": "anything?"})
    assert r.status_code == 200
    assert r.json()["sources"] == []


def test_pdf_pages_are_cited_by_page_number(client):
    pdf = make_pdf(["The cafeteria opens at noon.", "The parking garage closes at midnight."])
    r = upload(client, "rules.pdf", pdf)
    assert r.json()["pages"] == 2
    body = client.post("/api/ask", json={"question": "When does the parking garage close?"}).json()
    assert body["sources"][0]["page"] == 2


def test_filter_by_document(client):
    a = upload(client, "a.txt", b"The blue door code is 1234.").json()["id"]
    b = upload(client, "b.txt", b"The red door code is 9876.").json()["id"]
    body = client.post("/api/ask", json={"question": "door code", "document_ids": [b]}).json()
    assert {s["document_id"] for s in body["sources"]} == {b}
    assert a != b


def test_delete_document(client):
    doc_id = upload(client, "a.txt", b"Some text.").json()["id"]
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc_id}").status_code == 404
    # its chunks are gone too, so a question finds nothing
    assert client.post("/api/ask", json={"question": "Some text"}).json()["sources"] == []


def test_rejects_unsupported_file(client):
    r = upload(client, "photo.png", b"\x89PNG....")
    assert r.status_code == 415


def test_rejects_empty_question(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={"question": "   "}).status_code == 422


def test_data_folder_refuses_a_different_embedding_model(tmp_path):
    from app.store import Store

    Store(tmp_path / "db.sqlite3", "fake").db.close()
    with pytest.raises(RuntimeError, match="was indexed with 'fake'"):
        Store(tmp_path / "db.sqlite3", "openai:text-embedding-3-small")


class FailingEmbedder:
    def embed(self, texts):
        from app.providers import ProviderError
        raise ProviderError("Embedding step failed. Can't reach OpenAI from this computer.")


def test_provider_failure_returns_clear_json_error(client):
    client.app.state.embedder = FailingEmbedder()
    r = upload(client, "a.txt", b"Some text.")
    assert r.status_code == 502
    assert "Can't reach OpenAI" in r.json()["detail"]
    assert client.get("/api/documents").json() == []  # nothing half-saved


def test_unexpected_error_is_still_json(tmp_path):
    settings = Settings(provider="fake", openai_api_key=None, chat_model="", embed_model="", data_dir=tmp_path)
    app = create_app(settings)

    @app.get("/boom")
    def boom():
        raise ValueError("bad thing")

    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get("/boom")
    assert r.status_code == 500
    assert r.json() == {"detail": "Server error: ValueError: bad thing"}


def test_openai_errors_are_explained():
    import httpx
    import openai

    from app.providers import OpenAIEmbedder, ProviderError

    def fail(**kw):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/embeddings"))

    from types import SimpleNamespace
    client = SimpleNamespace(embeddings=SimpleNamespace(create=fail))
    with pytest.raises(ProviderError, match="Can't reach OpenAI"):
        OpenAIEmbedder(client, "m").embed(["x"])
