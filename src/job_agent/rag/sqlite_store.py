from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from job_agent.models import DocumentChunk, IndexStats, JobPosting
from job_agent.rag.store_base import (
    NAMESPACE_GITHUB,
    NAMESPACE_RESUME,
    NAMESPACE_SEEN_JOBS,
    job_seen_ids,
)


class SQLiteVectorStore:
    """Zero-dependency local SQLite vector store with NumPy exact cosine similarity."""

    backend_name = "local"

    def __init__(self, db_path: Path | str = Path(".state/state.db")) -> None:
        self.db_path = Path(db_path)
        self._conn: sqlite3.Connection | None = None

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._init_schema(self._conn)
        return self._conn

    @staticmethod
    def _init_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                namespace TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                source_type TEXT NOT NULL,
                source_name TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                section_title TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                embedding BLOB NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace, chunk_id)
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_ns_doc ON chunks (namespace, doc_id);

            CREATE TABLE IF NOT EXISTS seen_jobs (
                key_id TEXT PRIMARY KEY,
                job_uid TEXT NOT NULL,
                dedup_key TEXT NOT NULL,
                source TEXT NOT NULL,
                company TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                processed_at TEXT NOT NULL
            );
            """
        )
        conn.commit()

    def ensure_ready(self) -> None:
        self._connect()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def get_document_hash(self, namespace: str, doc_id: str) -> str | None:
        conn = self._connect()
        row = conn.execute(
            "SELECT content_hash FROM chunks WHERE namespace = ? AND doc_id = ? LIMIT 1",
            (namespace, doc_id),
        ).fetchone()
        return str(row["content_hash"]) if row else None

    def delete_document(self, namespace: str, doc_id: str) -> int:
        conn = self._connect()
        cur = conn.execute(
            "DELETE FROM chunks WHERE namespace = ? AND doc_id = ?",
            (namespace, doc_id),
        )
        conn.commit()
        return cur.rowcount

    def upsert_document(
        self,
        namespace: str,
        doc_id: str,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")
        conn = self._connect()
        now = datetime.now(UTC).isoformat()
        with conn:
            conn.execute(
                "DELETE FROM chunks WHERE namespace = ? AND doc_id = ?",
                (namespace, doc_id),
            )
            rows = [
                (
                    namespace,
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.source_type,
                    chunk.source_name,
                    chunk.chunk_index,
                    chunk.section_title,
                    chunk.content,
                    chunk.content_hash,
                    json.dumps(chunk.metadata),
                    np.asarray(vec, dtype=np.float32).tobytes(),
                    now,
                )
                for chunk, vec in zip(chunks, vectors, strict=True)
            ]
            conn.executemany(
                """
                INSERT INTO chunks (
                    namespace, chunk_id, doc_id, source_type, source_name,
                    chunk_index, section_title, content, content_hash,
                    metadata_json, embedding, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def list_doc_ids(self, namespace: str) -> set[str]:
        conn = self._connect()
        rows = conn.execute(
            "SELECT DISTINCT doc_id FROM chunks WHERE namespace = ?",
            (namespace,),
        ).fetchall()
        return {str(r["doc_id"]) for r in rows}

    def clear_namespace(self, namespace: str) -> None:
        conn = self._connect()
        with conn:
            if namespace == NAMESPACE_SEEN_JOBS:
                conn.execute("DELETE FROM seen_jobs")
            else:
                conn.execute("DELETE FROM chunks WHERE namespace = ?", (namespace,))

    def query_dense(
        self, namespace: str, query_vector: list[float], top_k: int
    ) -> list[tuple[DocumentChunk, float]]:
        if top_k <= 0:
            return []
        conn = self._connect()
        rows = conn.execute(
            "SELECT * FROM chunks WHERE namespace = ?",
            (namespace,),
        ).fetchall()
        if not rows:
            return []

        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0.0:
            q = q / q_norm

        matrix = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        matrix = matrix / norms
        scores = matrix @ q

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: list[tuple[DocumentChunk, float]] = []
        for idx in top_indices:
            r = rows[int(idx)]
            chunk = DocumentChunk(
                chunk_id=str(r["chunk_id"]),
                doc_id=str(r["doc_id"]),
                source_type="resume" if r["source_type"] == "resume" else "github_repo",
                source_name=str(r["source_name"]),
                chunk_index=int(r["chunk_index"]),
                section_title=str(r["section_title"]),
                content=str(r["content"]),
                content_hash=str(r["content_hash"]),
                metadata=json.loads(r["metadata_json"]),
            )
            results.append((chunk, float(scores[int(idx)])))
        return results

    def filter_seen_jobs(self, jobs: list[JobPosting]) -> set[str]:
        if not jobs:
            return set()
        conn = self._connect()
        id_to_uids: dict[str, list[str]] = {}
        for job in jobs:
            uid_id, dedup_id = job_seen_ids(job)
            id_to_uids.setdefault(uid_id, []).append(job.job_uid)
            id_to_uids.setdefault(dedup_id, []).append(job.job_uid)

        keys = list(id_to_uids.keys())
        seen_uids: set[str] = set()
        for i in range(0, len(keys), 500):
            batch = keys[i : i + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"SELECT key_id FROM seen_jobs WHERE key_id IN ({placeholders})",
                batch,
            ).fetchall()
            for r in rows:
                seen_uids.update(id_to_uids.get(str(r["key_id"]), []))
        return seen_uids

    def mark_jobs_seen(
        self,
        jobs: list[JobPosting],
        statuses: dict[str, str],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        del embeddings
        if not jobs:
            return
        conn = self._connect()
        now = datetime.now(UTC).isoformat()
        rows: list[tuple[str, str, str, str, str, str, str, str]] = []
        for job in jobs:
            uid_id, dedup_id = job_seen_ids(job)
            status = statuses.get(job.job_uid, "processed")
            rows.append(
                (
                    uid_id,
                    job.job_uid,
                    job.dedup_key,
                    job.source,
                    job.company,
                    job.title,
                    status,
                    now,
                )
            )
            rows.append(
                (
                    dedup_id,
                    job.job_uid,
                    job.dedup_key,
                    job.source,
                    job.company,
                    job.title,
                    status,
                    now,
                )
            )
        with conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO seen_jobs (
                    key_id, job_uid, dedup_key, source, company, title, status, processed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def clear_non_published_seen_jobs(self) -> int:
        """Delete seen_jobs entries except those already published as GitHub Issues."""
        conn = self._connect()
        with conn:
            cur = conn.execute("DELETE FROM seen_jobs WHERE status NOT LIKE 'published:%'")
        return cur.rowcount

    def get_stats(self) -> IndexStats:
        conn = self._connect()
        counts: dict[str, int] = {
            NAMESPACE_RESUME: 0,
            NAMESPACE_GITHUB: 0,
            NAMESPACE_SEEN_JOBS: 0,
        }
        for row in conn.execute(
            "SELECT namespace, COUNT(*) AS cnt FROM chunks GROUP BY namespace"
        ).fetchall():
            counts[str(row["namespace"])] = int(row["cnt"])
        seen_cnt = conn.execute("SELECT COUNT(*) AS cnt FROM seen_jobs").fetchone()["cnt"]
        counts[NAMESPACE_SEEN_JOBS] = int(seen_cnt)
        return IndexStats(
            backend=self.backend_name,
            namespaces=counts,
            total_vectors=sum(counts.values()),
        )
