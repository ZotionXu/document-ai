# Document AI

Ask questions about your own documents (PDF, TXT, Markdown) and get short answers that cite the page they came from.

It is a retrieval-augmented generation (RAG) app written in Python:

1. **Upload**: text is pulled out of each page (`pypdf`), split into overlapping chunks, turned into vectors by an embedding model, and saved in SQLite.
2. **Ask**: the question becomes a vector too; the closest chunks (cosine similarity, NumPy) are sent to the chat model with instructions to answer only from them and cite `[1]`, `[2]`.
3. **Answer**: the API returns the answer, the sources (file, page, score, whether the answer cited it) and how long each step took.

## Run it

Python 3.11 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit .env
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs to upload a file and ask questions from the browser.

`PROVIDER=fake` in `.env` runs everything offline with no API key: a keyword-based stand-in for the embedding model and an answer that just quotes the best chunk. Use it to try the app for free.
`PROVIDER=openai` uses the real OpenAI API (a few cents for small documents) and needs `OPENAI_API_KEY`.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/documents` | Upload a file (form field `file`). 201, or 415 for an unsupported or image-only file |
| GET | `/api/documents` | List documents with page and chunk counts |
| DELETE | `/api/documents/{id}` | Delete a document and its chunks. 204 or 404 |
| POST | `/api/ask` | `{"question": "...", "document_ids": [1], "top_k": 4}` → answer, sources, `timings_ms` |
| GET | `/health` | Status and which provider is active |

## Tests and measurements

```bash
pytest                         # 16 tests, offline, no key needed
python scripts/bench.py        # with the server running: seconds per answer, retrieval hit rate
```

`bench.py` uploads `samples/northwind-handbook.md` (a made-up handbook), asks 8 questions with known answers 10 times, and prints the median and p90 seconds per answer and how often the right chunk ranked first. Run it with `PROVIDER=openai` to get real numbers.

## Design notes

- **Why chunks overlap**: a sentence on a boundary still appears whole in one chunk.
- **Why brute-force search**: every chunk is scored with one matrix multiplication. It is exact and fast for thousands of chunks. For millions, a vector database (Pinecone, Postgres + pgvector) with an approximate index would be the next step.
- **Why the providers sit behind small interfaces** (`app/providers.py`): tests run with fakes, and switching model vendors touches one file.
- **Grounding**: the prompt tells the model to use only the sources and to say when it doesn't know. With `MIN_SCORE` set, questions that match nothing skip the model call entirely.
- **Uploads are one transaction**: a document and all its chunks are saved together or not at all.

## Project layout

```
app/
  main.py        HTTP routes (FastAPI)
  parsing.py     file -> pages of text
  chunking.py    pages -> overlapping chunks
  providers.py   embedding + chat model (OpenAI, and offline fakes)
  store.py       SQLite storage and vector search
  qa.py          retrieval, prompt, citations, timing
scripts/bench.py measurements
tests/           pytest
```
