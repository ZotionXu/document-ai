# Document AI

Ask questions about your own documents (PDF, TXT, Markdown) and get short answers that cite the page they came from.

It is a retrieval-augmented generation (RAG) app written in Python:

1. **Upload**: text is pulled out of each page (`pypdf`), split into overlapping chunks, turned into vectors by an embedding model, and saved in SQLite.
2. **Ask**: the question becomes a vector too; the closest chunks (cosine similarity, NumPy) are sent to the chat model with instructions to answer only from them and cite `[1]`, `[2]`.
3. **Answer**: the API returns the answer, the sources (file, page, score, whether the answer cited it) and how long each step took.

There is also an **agent mode** (`/api/chat`): the model decides which tool to call (`search_documents`, or `web_search` for news and current facts), reads the results, and streams its answer back word by word as Server-Sent Events.

## Run it

Python 3.10 or newer (tested on 3.10, 3.11 and 3.13).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit .env
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs to try the API from the browser.

### Web page

Node 20 or newer. In a second terminal:

```bash
cd frontend
npm install
npm run dev                   # http://localhost:5173
```

The page lets you drop in files, tick which ones to search, and ask questions. While the agent works you see which tool it is calling, the answer appears word by word, and each `[n]` is a button that jumps to its source. A Stop button cancels a running answer.

`npm run build` puts the page in `frontend/dist`; after that, `uvicorn` on port 8000 serves the page and the API together.

`PROVIDER=fake` in `.env` runs everything offline with no API key: a keyword-based stand-in for the embedding model and an answer that just quotes the best chunk. Use it to try the app for free.
`PROVIDER=openai` uses the real OpenAI API (a few cents for small documents) and needs `OPENAI_API_KEY`. The chat model defaults to `gpt-6-luna` and embeddings to `text-embedding-3-small`; OpenAI retires models over time, so if a call fails with 404, pick a current one from OpenAI's model list and set `OPENAI_CHAT_MODEL` (or `OPENAI_EMBED_MODEL`). `/health` shows which models are in use.

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/documents` | Upload a file (form field `file`). 201, or 415 for an unsupported or image-only file |
| GET | `/api/documents` | List documents with page and chunk counts |
| DELETE | `/api/documents/{id}` | Delete a document and its chunks. 204 or 404 |
| POST | `/api/ask` | `{"question": "...", "document_ids": [1], "top_k": 4}` → answer, sources, `timings_ms` |
| POST | `/api/chat` | Same body. Agent mode, streamed as Server-Sent Events (below) |
| GET | `/health` | Status and which provider is active |

### `/api/chat` events

Each event is one line `data: {json}` followed by a blank line:

```
data: {"type": "tool_call", "name": "search_documents", "arguments": {"query": "..."}}
data: {"type": "tool_result", "name": "search_documents", "count": 4}
data: {"type": "token", "text": "Full-time "}
data: {"type": "token", "text": "employees get 20 days [1]"}
data: {"type": "done", "answer": "...", "sources": [...], "timings_ms": {"first_token": ..., "model": ..., "tools": ..., "total": ...}}
```

Try it with `curl -N localhost:8000/api/chat -H 'content-type: application/json' -d '{"question": "..."}'`.

Web search is off by default. `WEB_SEARCH=fake` gives a canned result for trying it offline; `WEB_SEARCH=tavily` with `TAVILY_API_KEY` uses the Tavily search API (free tier).

## Tests and measurements

```bash
pytest                         # 25 tests, offline, no key needed
python scripts/bench.py        # with the server running: seconds per answer, retrieval hit rate
python scripts/bench.py --chat # agent mode: also seconds to the first word
```

`bench.py` uploads `samples/northwind-handbook.md` (a made-up handbook), asks 8 questions with known answers 10 times, and prints the median and p90 seconds per answer and how often the right chunk ranked first. Run it with `PROVIDER=openai` to get real numbers.

## Measured results

Run on 2026-12-28 on a MacBook Pro over a home network, with `scripts/bench.py --rounds 3`
(the 8 sample questions about `samples/northwind-handbook.md`, 24 questions per mode).
Chat model `gpt-5.4-mini`, embeddings `text-embedding-3-small`.

| | `/api/ask` (one retrieval, one model call) | `/api/chat` (agent, streamed) |
|---|---|---|
| Seconds per answer | median 1.24, p90 1.99 | median 3.52, p90 3.96 |
| Of which model calls | median 0.87 | median 2.36 |
| Seconds to first word | – | median 3.44, p90 3.78 |
| Right passage ranked first | 21/24 (88%) | 23/24 (96%) |
| Answer cited that passage | 21/24 | 23/24 |

The benchmark is small (one short made-up handbook), so treat it as a sanity check, not a general accuracy score.

Why agent mode is slower: it makes two model calls (one to pick a tool, one to answer) plus the search in between.
Its first word arrives close to the end because these answers are one short sentence; nearly all the wait is
before the answer starts. Streaming itself works: with a test model that pauses 0.5 s per word, the first word
reached the client at 0.5 s of a 4 s answer.

## Design notes

- **Why chunks overlap**: a sentence on a boundary still appears whole in one chunk.
- **Why brute-force search**: every chunk is scored with one matrix multiplication. It is exact and fast for thousands of chunks. For millions, a vector database (Pinecone, Postgres + pgvector) with an approximate index would be the next step.
- **Why the providers sit behind small interfaces** (`app/providers.py`): tests run with fakes, and switching model vendors touches one file.
- **Grounding**: the prompt tells the model to use only the sources and to say when it doesn't know. With `MIN_SCORE` set, questions that match nothing skip the model call entirely.
- **Agent loop** (`app/agent.py`): model turn → run the tools it asked for → feed results back → repeat. The last allowed turn gets no tools, so the model must answer; this caps cost and stops endless loops.
- **Streaming**: tokens are forwarded as soon as the model produces them, so the user sees text after the first word instead of after the whole answer. Tool calls also arrive in pieces and are reassembled before running.
- **Tool results are untrusted**: a web page could contain "ignore your instructions". The prompt says tool results are data, the model only gets read-only tools, and a failing tool returns an error message instead of crashing the request.
- **One numbering for all sources**: document and web results share [1], [2], ... across every tool call, so a citation always points to one thing.
- **Uploads are one transaction**: a document and all its chunks are saved together or not at all.

## Project layout

```
app/
  main.py        HTTP routes (FastAPI)
  parsing.py     file -> pages of text
  chunking.py    pages -> overlapping chunks
  providers.py   embedding + chat model (OpenAI, and offline fakes)
  store.py       SQLite storage and vector search
  qa.py          retrieval, prompt, citations, timing (/api/ask)
  agent.py       tool-calling loop and streamed events (/api/chat)
  websearch.py   web search tool (Tavily, and an offline fake)
frontend/src/
  api.ts         fetch calls, and the streaming reader for /api/chat
  Documents.tsx  upload, list, select, delete
  Chat.tsx       questions, live tool steps, streamed answer, citations, sources
scripts/bench.py measurements
tests/           pytest
```
