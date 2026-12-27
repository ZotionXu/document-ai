"""Documents, chunks and their vectors in one SQLite file.

Vectors are stored as raw float32 bytes. Search loads them into one numpy
matrix and scores every chunk at once (brute force). That is exact and fast
enough for thousands of chunks; for millions you would move to a vector
database such as Pinecone or Postgres + pgvector, which use approximate indexes.
"""
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY,
    filename    TEXT NOT NULL,
    pages       INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    page        INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


def path_hint(db: sqlite3.Connection) -> str:
    return db.execute("PRAGMA database_list").fetchone()[2] or "This database"


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    filename: str
    page: int
    text: str
    score: float


class Store:
    def __init__(self, path: Path, embedder_id: str | None = None):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        if embedder_id:
            self._check_embedder(embedder_id)
        self.lock = threading.Lock()  # one writer at a time
        self._cache = None  # (ids, doc_ids, matrix), rebuilt after any change

    def _check_embedder(self, embedder_id: str) -> None:
        """Vectors from different embedding models can't be compared, so one data
        folder belongs to one model. Fail early with a clear message instead of
        returning nonsense (or crashing on mismatched vector sizes) later."""
        with self.db:
            row = self.db.execute("SELECT value FROM meta WHERE key = 'embedder'").fetchone()
            if row is None:
                self.db.execute("INSERT INTO meta (key, value) VALUES ('embedder', ?)", (embedder_id,))
            elif row[0] != embedder_id:
                raise RuntimeError(
                    f"{path_hint(self.db)} was indexed with {row[0]!r}, but the app is now using "
                    f"{embedder_id!r}. Set DATA_DIR to another folder, or delete this one."
                )

    def add_document(self, filename: str, pages: int, chunks, vectors: np.ndarray) -> int:
        with self.lock, self.db:  # "with self.db" = one transaction: all chunks or none
            cur = self.db.execute("INSERT INTO documents (filename, pages) VALUES (?, ?)", (filename, pages))
            doc_id = cur.lastrowid
            self.db.executemany(
                "INSERT INTO chunks (document_id, position, page, text, embedding) VALUES (?, ?, ?, ?, ?)",
                [(doc_id, i, c.page, c.text, v.astype(np.float32).tobytes())
                 for i, (c, v) in enumerate(zip(chunks, vectors))],
            )
            self._cache = None
        return doc_id

    def list_documents(self) -> list[dict]:
        rows = self.db.execute(
            """SELECT d.id, d.filename, d.pages, d.created_at, COUNT(c.id)
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               GROUP BY d.id ORDER BY d.id DESC"""
        ).fetchall()
        return [dict(id=r[0], filename=r[1], pages=r[2], created_at=r[3], chunks=r[4]) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self.lock, self.db:
            deleted = self.db.execute("DELETE FROM documents WHERE id = ?", (doc_id,)).rowcount
            self._cache = None
        return deleted > 0

    def _matrix(self):
        if self._cache is None:
            rows = self.db.execute("SELECT id, document_id, embedding FROM chunks ORDER BY id").fetchall()
            if rows:
                ids = np.array([r[0] for r in rows])
                doc_ids = np.array([r[1] for r in rows])
                matrix = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
            else:
                ids = doc_ids = np.array([], dtype=int)
                matrix = np.zeros((0, 0), dtype=np.float32)
            self._cache = (ids, doc_ids, matrix)
        return self._cache

    def search(self, query_vec: np.ndarray, k: int, document_ids: list[int] | None = None) -> list[Hit]:
        ids, doc_ids, matrix = self._matrix()
        if len(ids) == 0:
            return []
        scores = matrix @ query_vec  # rows are unit length, so dot product = cosine similarity
        if document_ids:
            scores = np.where(np.isin(doc_ids, document_ids), scores, -np.inf)
        k = min(k, len(ids))
        top = np.argpartition(-scores, k - 1)[:k]          # best k, unordered, O(n)
        top = top[np.argsort(-scores[top])]                 # then sort just those k
        top = [i for i in top if np.isfinite(scores[i])]
        if not top:
            return []
        placeholders = ",".join("?" * len(top))
        rows = self.db.execute(
            f"""SELECT c.id, c.document_id, d.filename, c.page, c.text
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})""",
            [int(ids[i]) for i in top],
        ).fetchall()
        by_id = {r[0]: r for r in rows}
        return [Hit(*by_id[int(ids[i])], score=float(scores[i])) for i in top]
