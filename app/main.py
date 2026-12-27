"""HTTP API. Try it at http://localhost:8000/docs after `uvicorn app.main:app --reload`."""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Agent
from .chunking import chunk_pages
from .config import Settings, load_settings
from .parsing import UnsupportedFile, extract_pages
from .providers import ProviderError, build_providers
from .qa import answer_question
from .store import Store
from .websearch import build_web_search

log = logging.getLogger("document_ai")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.embedder, app.state.chat = build_providers(settings)
        embedder_id = "fake" if settings.provider == "fake" else f"{settings.provider}:{settings.embed_model}"
        app.state.store = Store(settings.data_dir / "document_ai.sqlite3", embedder_id)
        app.state.web = build_web_search(settings)
        yield
        app.state.store.db.close()

    app = FastAPI(title="Document AI", lifespan=lifespan)

    # Errors always come back as JSON {"detail": ...}, never as a bare text page,
    # so clients (the web page, bench.py) can show what went wrong.
    @app.exception_handler(ProviderError)
    async def provider_failed(request: Request, exc: ProviderError):
        log.warning("AI provider failed: %s", exc)
        return JSONResponse(status_code=502, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        log.exception("unexpected error")
        return JSONResponse(status_code=500, content={"detail": f"Server error: {type(exc).__name__}: {exc}"})

    class AskRequest(BaseModel):
        question: str = Field(min_length=1, max_length=2000)
        document_ids: list[int] | None = None  # None = search every document
        top_k: int | None = Field(default=None, ge=1, le=20)

    @app.get("/health")
    def health(request: Request):
        s = request.app.state.settings
        models = {} if s.provider == "fake" else {"chat_model": s.chat_model, "embed_model": s.embed_model}
        return {"status": "ok", "provider": s.provider, **models}

    @app.post("/api/documents", status_code=status.HTTP_201_CREATED)
    async def upload(request: Request, file: UploadFile = File(...)):
        s = request.app.state.settings
        data = await file.read()
        if len(data) > s.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {s.max_upload_mb} MB")
        try:
            pages = extract_pages(file.filename or "", data)
        except UnsupportedFile as e:
            raise HTTPException(415, str(e))
        chunks = chunk_pages(pages, s.chunk_size, s.chunk_overlap)
        vectors = request.app.state.embedder.embed([c.text for c in chunks])
        doc_id = request.app.state.store.add_document(file.filename, len(pages), chunks, vectors)
        log.info("indexed %s: %d pages, %d chunks", file.filename, len(pages), len(chunks))
        return {"id": doc_id, "filename": file.filename, "pages": len(pages), "chunks": len(chunks)}

    @app.get("/api/documents")
    def list_documents(request: Request):
        return request.app.state.store.list_documents()

    @app.delete("/api/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(doc_id: int, request: Request):
        if not request.app.state.store.delete_document(doc_id):
            raise HTTPException(404, "Document not found")

    @app.post("/api/ask")
    def ask(body: AskRequest, request: Request):
        # A plain "def" (not async): FastAPI runs it in a thread pool, so a slow
        # model call doesn't block other requests.
        st = request.app.state
        if not body.question.strip():
            raise HTTPException(422, "Question is empty")
        result = answer_question(body.question.strip(), st.store, st.embedder, st.chat,
                                 body.top_k or st.settings.top_k, body.document_ids,
                                 st.settings.min_score)
        log.info("answered in %.0f ms (llm %.0f ms)", result.timings_ms["total"], result.timings_ms["llm"])
        return {"answer": result.answer, "sources": result.sources, "timings_ms": result.timings_ms}

    @app.post("/api/chat")
    def chat(body: AskRequest, request: Request):
        """Agent mode: the model picks tools (documents, web) and the answer streams back
        as Server-Sent Events: lines of `data: {json}` separated by a blank line."""
        st = request.app.state
        question = body.question.strip()
        if not question:
            raise HTTPException(422, "Question is empty")
        agent = Agent(st.store, st.embedder, st.chat, st.web,
                      top_k=body.top_k or st.settings.top_k, min_score=st.settings.min_score)

        def events():
            try:
                for event in agent.run(question, body.document_ids):
                    if event["type"] == "done":
                        log.info("chat answered: first token %s ms, total %s ms",
                                 event["timings_ms"]["first_token"], event["timings_ms"]["total"])
                    yield f"data: {json.dumps(event)}\n\n"
            except ProviderError as e:
                log.warning("chat failed: %s", e)
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"
            except Exception as e:
                log.exception("chat failed")
                yield f"data: {json.dumps({'type': 'error', 'message': f'Server error: {type(e).__name__}'})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    # After `npm run build`, the API also serves the web page, so one server runs everything.
    # (Mounted last, so /api routes win.)
    dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if dist.is_dir():
        app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")

    return app


app = create_app()
