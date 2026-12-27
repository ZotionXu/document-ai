"""Measure real numbers for the resume: seconds per answer and retrieval hit rate.

Usage (server running on :8000):
    python scripts/bench.py                 # /api/ask, 10 rounds over the sample questions
    python scripts/bench.py --chat          # /api/chat (agent + streaming): also time to first word
    python scripts/bench.py --rounds 3

It uploads samples/northwind-handbook.md, asks each question below, and checks
whether the chunk that holds the answer came back as source [1].
Only the numbers printed here should go on a resume.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

SAMPLE = Path(__file__).parent.parent / "samples" / "northwind-handbook.md"

# (question, a phrase that only appears in the chunk holding the answer)
CASES = [
    ("How many paid days off do full-time employees get each year?", "20 days of paid time off"),
    ("What are the core working hours?", "Core hours are 10:00 to 16:00"),
    ("How many days a week can I work from home?", "remotely up to 3 days"),
    ("How often are laptops replaced?", "replaced every 3 years"),
    ("What is the daily meal limit on a business trip?", "60 dollars per day"),
    ("How soon do I need to report a broken laptop?", "within 24 hours"),
    ("How many unused vacation days carry over to next year?", "maximum of 5 days"),
    ("When is the Redmond office open?", "open from 8:00 to 19:00"),
]


def as_json(r: httpx.Response):
    """Return the JSON body, or stop with the status code and the start of the body."""
    try:
        body = r.json()
    except ValueError:
        raise SystemExit(f"{r.request.method} {r.request.url.path} returned status {r.status_code} "
                         f"and no JSON: {r.text[:300]!r}. Check the server terminal for the error.")
    if r.status_code >= 400:
        raise SystemExit(f"{r.request.method} {r.request.url.path} failed ({r.status_code}): "
                         f"{body.get('detail', body) if isinstance(body, dict) else body}")
    return body


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def ask_chat(c, question, doc_id):
    """Stream /api/chat; return (seconds to first word, final 'done' event)."""
    t = time.perf_counter()
    first = None
    with c.stream("POST", "/api/chat", json={"question": question, "document_ids": [doc_id]}) as r:
        if r.status_code >= 400:
            r.read()
            as_json(r)
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "token" and first is None:
                first = time.perf_counter() - t
            if event["type"] == "error":
                raise SystemExit(f"/api/chat failed: {event['message']}")
            if event["type"] == "done":
                return first, event
    raise RuntimeError("stream ended without a 'done' event")


def main():
    ap = argparse.ArgumentParser()
    # 127.0.0.1, not "localhost": on some Macs localhost resolves to IPv6 (::1) first,
    # while uvicorn listens on IPv4 only.
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--chat", action="store_true", help="benchmark the agent endpoint instead")
    args = ap.parse_args()

    # trust_env=False: ignore HTTP(S)_PROXY settings (e.g. from a VPN), which can send
    # requests for our own local server through the proxy and get back an empty page.
    with httpx.Client(base_url=args.base, timeout=120, trust_env=False) as c:
        try:
            health = c.get("/health")
        except httpx.ConnectError:
            raise SystemExit(f"Can't connect to {args.base}. Start the server first: uvicorn app.main:app")
        try:
            info = health.json()
            provider = info["provider"]
        except (ValueError, KeyError):
            raise SystemExit(f"{args.base}/health did not return the server's JSON "
                             f"(status {health.status_code}, body {health.text[:200]!r}). "
                             "Is uvicorn running on that address?")
        print("provider:", provider)
        if "chat_model" in info:
            print("chat model:", info["chat_model"], "| embedding model:", info["embed_model"])
        doc = as_json(c.post("/api/documents", files={"file": (SAMPLE.name, SAMPLE.read_bytes())}))
        totals, llms, firsts, hits, cited = [], [], [], 0, 0
        try:
            for _ in range(args.rounds):
                for question, phrase in CASES:
                    t = time.perf_counter()
                    if args.chat:
                        first, body = ask_chat(c, question, doc["id"])
                        if first is not None:
                            firsts.append(first)
                        llms.append(body["timings_ms"]["model"] / 1000)
                    else:
                        body = as_json(c.post("/api/ask", json={"question": question, "document_ids": [doc["id"]]}))
                        llms.append(body["timings_ms"]["llm"] / 1000)
                    totals.append(time.perf_counter() - t)
                    top = body["sources"][0] if body["sources"] else None
                    if top and phrase in top["text"]:
                        hits += 1
                        cited += top["cited"]
        finally:
            c.delete(f"/api/documents/{doc['id']}")

    n = len(totals)
    print(f"questions asked:          {n}")
    print(f"seconds per answer:       median {statistics.median(totals):.2f}, p90 {pct(totals, 90):.2f}")
    print(f"  of which model calls:   median {statistics.median(llms):.2f}")
    if firsts:
        print(f"seconds to first word:    median {statistics.median(firsts):.2f}, p90 {pct(firsts, 90):.2f}")
    print(f"right chunk ranked #1:    {hits}/{n} ({hits / n:.0%})")
    print(f"answer cited that chunk:  {cited}/{n}")


if __name__ == "__main__":
    main()
