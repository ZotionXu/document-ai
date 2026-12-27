"""Measure real numbers for the resume: seconds per answer and retrieval hit rate.

Usage (server running on :8000):
    python scripts/bench.py                 # 10 rounds over the sample questions
    python scripts/bench.py --rounds 3

It uploads samples/northwind-handbook.md, asks each question below, and checks
whether the chunk that holds the answer came back as source [1].
Only the numbers printed here should go on a resume.
"""
import argparse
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


def pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--rounds", type=int, default=10)
    args = ap.parse_args()

    with httpx.Client(base_url=args.base, timeout=120) as c:
        print("provider:", c.get("/health").json()["provider"])
        doc = c.post("/api/documents", files={"file": (SAMPLE.name, SAMPLE.read_bytes())}).json()
        totals, llms, hits, cited = [], [], 0, 0
        try:
            for _ in range(args.rounds):
                for question, phrase in CASES:
                    t = time.perf_counter()
                    r = c.post("/api/ask", json={"question": question, "document_ids": [doc["id"]]})
                    wall = time.perf_counter() - t
                    r.raise_for_status()
                    body = r.json()
                    totals.append(wall)
                    llms.append(body["timings_ms"]["llm"] / 1000)
                    top = body["sources"][0] if body["sources"] else None
                    if top and phrase in top["text"]:
                        hits += 1
                        cited += top["cited"]
        finally:
            c.delete(f"/api/documents/{doc['id']}")

    n = len(totals)
    print(f"questions asked:          {n}")
    print(f"seconds per answer:       median {statistics.median(totals):.2f}, p90 {pct(totals, 90):.2f}")
    print(f"  of which model call:    median {statistics.median(llms):.2f}")
    print(f"right chunk ranked #1:    {hits}/{n} ({hits / n:.0%})")
    print(f"answer cited that chunk:  {cited}/{n}")


if __name__ == "__main__":
    main()
