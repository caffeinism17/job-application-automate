from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

from pinecone import Pinecone, ServerlessSpec

from job_agent.models import DocumentChunk, IndexStats, JobPosting
from job_agent.rag.store_base import (
    NAMESPACE_GITHUB,
    NAMESPACE_RESUME,
    NAMESPACE_SEEN_JOBS,
    job_seen_ids,
)

logger = logging.getLogger(__name__)

# Keep Pinecone metadata comfortably under the 40 KB per-vector limit.
_MAX_METADATA_CONTENT_BYTES = 34_000
# Keep GET /vectors/fetch URIs safely below nginx ~8 KB request-URI limits (414).
_FETCH_BATCH_SIZE = 80


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _scalar_metadata(meta: dict[str, Any]) -> dict[str, str | int | float | bool | list[str]]:
    clean: dict[str, str | int | float | bool | list[str]] = {}
    for key, val in meta.items():
        if (
            isinstance(val, (str, int, float, bool))
            or isinstance(val, list)
            and all(isinstance(x, str) for x in val)
        ):
            clean[key] = val
    return clean


class PineconeVectorStore:
    """Pinecone Serverless Free Tier vector store using hierarchical IDs & namespaces."""

    backend_name = "pinecone"

    def __init__(
        self,
        api_key: str,
        index_name: str = "job-agent",
        dimension: int = 768,
        cloud: str = "aws",
        region: str = "us-east-1",
        *,
        client: Any | None = None,
        index: Any | None = None,
    ) -> None:
        if not api_key and client is None and index is None:
            raise ValueError("PINECONE_API_KEY is required when VECTOR_BACKEND=pinecone.")
        self.index_name = index_name
        self.dimension = dimension
        self.cloud = cloud
        self.region = region
        self._pc = (
            client if client is not None else (Pinecone(api_key=api_key) if api_key else None)
        )
        self._index = index

    def ensure_ready(self) -> None:
        if self._index is not None:
            return
        if self._pc is None:
            raise RuntimeError("Pinecone client is not initialized.")

        existing_names = {item["name"] for item in self._pc.list_indexes()}
        if self.index_name not in existing_names:
            logger.info(
                "Creating Pinecone serverless index '%s' (%s/%s, dim=%d)...",
                self.index_name,
                self.cloud,
                self.region,
                self.dimension,
            )
            self._pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )
            for _ in range(30):
                desc = self._pc.describe_index(self.index_name)
                ready = getattr(getattr(desc, "status", None), "ready", None)
                if ready is None and isinstance(desc, dict):
                    ready = desc.get("status", {}).get("ready")
                if ready:
                    break
                time.sleep(2)

        self._index = self._pc.Index(self.index_name)

    def _require_index(self) -> Any:
        if self._index is None:
            self.ensure_ready()
        return self._index

    @staticmethod
    def _extract_vectors_map(fetch_response: Any) -> dict[str, Any]:
        if isinstance(fetch_response, dict):
            return dict(fetch_response.get("vectors", {}))
        vectors = getattr(fetch_response, "vectors", None)
        return dict(vectors) if vectors else {}

    @staticmethod
    def _extract_metadata(record: Any) -> dict[str, Any]:
        if isinstance(record, dict):
            return dict(record.get("metadata") or {})
        meta = getattr(record, "metadata", None)
        return dict(meta) if meta else {}

    def get_document_hash(self, namespace: str, doc_id: str) -> str | None:
        index = self._require_index()
        probe_id = f"{doc_id}#chunk-0000"
        res = index.fetch(ids=[probe_id], namespace=namespace)
        vectors = self._extract_vectors_map(res)
        if probe_id not in vectors:
            return None
        meta = self._extract_metadata(vectors[probe_id])
        return str(meta["content_hash"]) if "content_hash" in meta else None

    def delete_document(self, namespace: str, doc_id: str) -> int:
        """Delete all chunks for doc_id using Pinecone Serverless list(prefix=...) + delete(ids=...)."""
        index = self._require_index()
        prefix = f"{doc_id}#"
        deleted = 0
        try:
            for ids_batch in index.list(prefix=prefix, namespace=namespace):
                batch = list(ids_batch)
                if batch:
                    index.delete(ids=batch, namespace=namespace)
                    deleted += len(batch)
        except Exception as exc:
            msg = str(exc).lower()
            if "not found" not in msg and "404" not in msg:
                raise
        return deleted

    def upsert_document(
        self,
        namespace: str,
        doc_id: str,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length.")
        index = self._require_index()
        self.delete_document(namespace, doc_id)
        if not chunks:
            return 0

        records: list[dict[str, Any]] = []
        for chunk, vec in zip(chunks, vectors, strict=True):
            meta: dict[str, Any] = _scalar_metadata(chunk.metadata)
            meta.update(
                {
                    "doc_id": chunk.doc_id,
                    "source_type": chunk.source_type,
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                    "section_title": chunk.section_title,
                    "content_hash": chunk.content_hash,
                    "content": _truncate_utf8(chunk.content, _MAX_METADATA_CONTENT_BYTES),
                }
            )
            records.append({"id": chunk.chunk_id, "values": vec, "metadata": meta})

        for i in range(0, len(records), 100):
            index.upsert(vectors=records[i : i + 100], namespace=namespace)
        return len(records)

    def list_doc_ids(self, namespace: str) -> set[str]:
        index = self._require_index()
        doc_ids: set[str] = set()
        try:
            for ids_batch in index.list(namespace=namespace):
                for vec_id in ids_batch:
                    if "#chunk-" in vec_id:
                        doc_ids.add(vec_id.split("#chunk-", 1)[0])
        except Exception as exc:
            msg = str(exc).lower()
            if "not found" not in msg and "404" not in msg:
                raise
        return doc_ids

    def clear_namespace(self, namespace: str) -> None:
        index = self._require_index()
        try:
            index.delete(delete_all=True, namespace=namespace)
        except Exception as exc:
            msg = str(exc).lower()
            if "not found" not in msg and "404" not in msg:
                raise

    def query_dense(
        self, namespace: str, query_vector: list[float], top_k: int
    ) -> list[tuple[DocumentChunk, float]]:
        if top_k <= 0:
            return []
        index = self._require_index()
        res = index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
        )
        matches = (
            res.get("matches", [])
            if isinstance(res, dict)
            else (getattr(res, "matches", None) or [])
        )
        out: list[tuple[DocumentChunk, float]] = []
        for match in matches:
            vec_id = match["id"] if isinstance(match, dict) else match.id
            score = float(match["score"] if isinstance(match, dict) else match.score)
            meta = self._extract_metadata(match)
            extra = {
                k: v
                for k, v in meta.items()
                if k
                not in {
                    "doc_id",
                    "source_type",
                    "source_name",
                    "chunk_index",
                    "section_title",
                    "content_hash",
                    "content",
                }
            }
            chunk = DocumentChunk(
                chunk_id=vec_id,
                doc_id=str(meta.get("doc_id", vec_id.split("#chunk-", 1)[0])),
                source_type="resume" if meta.get("source_type") == "resume" else "github_repo",
                source_name=str(meta.get("source_name", "")),
                chunk_index=int(meta.get("chunk_index", 0)),
                section_title=str(meta.get("section_title", "General")),
                content=str(meta.get("content", "")),
                content_hash=str(meta.get("content_hash", "")),
                metadata=extra,
            )
            out.append((chunk, score))
        return out

    def filter_seen_jobs(self, jobs: list[JobPosting]) -> set[str]:
        if not jobs:
            return set()
        index = self._require_index()
        id_to_uids: dict[str, list[str]] = {}
        for job in jobs:
            uid_id, dedup_id = job_seen_ids(job)
            id_to_uids.setdefault(uid_id, []).append(job.job_uid)
            id_to_uids.setdefault(dedup_id, []).append(job.job_uid)

        all_ids = list(id_to_uids.keys())
        seen_uids: set[str] = set()
        for i in range(0, len(all_ids), _FETCH_BATCH_SIZE):
            batch = all_ids[i : i + _FETCH_BATCH_SIZE]
            res = index.fetch(ids=batch, namespace=NAMESPACE_SEEN_JOBS)
            found = self._extract_vectors_map(res)
            for key in found:
                seen_uids.update(id_to_uids.get(key, []))
        return seen_uids

    def mark_jobs_seen(
        self,
        jobs: list[JobPosting],
        statuses: dict[str, str],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        if not jobs:
            return
        index = self._require_index()
        now = datetime.now(UTC).isoformat()
        placeholder = [1.0] + [0.0] * (self.dimension - 1)
        records: list[dict[str, Any]] = []

        for job in jobs:
            uid_id, dedup_id = job_seen_ids(job)
            vec = (embeddings or {}).get(job.job_uid) or placeholder
            meta = {
                "job_uid": job.job_uid,
                "dedup_key": job.dedup_key,
                "source": job.source,
                "company": job.company[:120],
                "title": job.title[:160],
                "status": statuses.get(job.job_uid, "processed"),
                "processed_at": now,
            }
            records.append({"id": uid_id, "values": vec, "metadata": meta})
            records.append({"id": dedup_id, "values": vec, "metadata": meta})

        for i in range(0, len(records), 100):
            index.upsert(vectors=records[i : i + 100], namespace=NAMESPACE_SEEN_JOBS)

    def clear_non_published_seen_jobs(self) -> int:
        """Delete seen_jobs vectors except those already published as GitHub Issues."""
        index = self._require_index()
        deleted = 0
        try:
            for ids_batch in index.list(namespace=NAMESPACE_SEEN_JOBS):
                all_ids = list(ids_batch)
                for i in range(0, len(all_ids), _FETCH_BATCH_SIZE):
                    sub_batch = all_ids[i : i + _FETCH_BATCH_SIZE]
                    res = index.fetch(ids=sub_batch, namespace=NAMESPACE_SEEN_JOBS)
                    found = self._extract_vectors_map(res)
                    to_delete = [
                        vec_id
                        for vec_id, rec in found.items()
                        if not str(self._extract_metadata(rec).get("status", "")).startswith(
                            "published:"
                        )
                    ]
                    if to_delete:
                        index.delete(ids=to_delete, namespace=NAMESPACE_SEEN_JOBS)
                        deleted += len(to_delete)
        except Exception as exc:
            msg = str(exc).lower()
            if "not found" not in msg and "404" not in msg:
                raise
        return deleted

    def get_stats(self) -> IndexStats:
        index = self._require_index()
        raw = index.describe_index_stats()
        ns_map = (
            raw.get("namespaces", {})
            if isinstance(raw, dict)
            else (getattr(raw, "namespaces", None) or {})
        )
        counts: dict[str, int] = {
            NAMESPACE_RESUME: 0,
            NAMESPACE_GITHUB: 0,
            NAMESPACE_SEEN_JOBS: 0,
        }
        for ns, info in ns_map.items():
            vec_count = (
                info.get("vector_count", 0)
                if isinstance(info, dict)
                else getattr(info, "vector_count", 0)
            )
            counts[str(ns)] = int(vec_count)
        total = (
            raw.get("total_vector_count")
            if isinstance(raw, dict)
            else getattr(raw, "total_vector_count", None)
        )
        if total is None:
            total = sum(counts.values())
        return IndexStats(backend=self.backend_name, namespaces=counts, total_vectors=int(total))
