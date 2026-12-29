from __future__ import annotations

import hashlib
from typing import Protocol

from job_agent.models import DocumentChunk, IndexStats, JobPosting

NAMESPACE_RESUME = "resume"
NAMESPACE_GITHUB = "github_repos"
NAMESPACE_SEEN_JOBS = "seen_jobs"


def job_seen_ids(job: JobPosting) -> tuple[str, str]:
    """Return deterministic (uid_id, dedup_id) keys for O(1) seen-job lookup."""
    uid_digest = hashlib.sha256(job.job_uid.encode("utf-8")).hexdigest()[:32]
    dedup_digest = hashlib.sha256(job.dedup_key.encode("utf-8")).hexdigest()[:32]
    return f"uid:{uid_digest}", f"dedup:{dedup_digest}"


class VectorStore(Protocol):
    backend_name: str

    def ensure_ready(self) -> None: ...

    def get_document_hash(self, namespace: str, doc_id: str) -> str | None: ...

    def upsert_document(
        self,
        namespace: str,
        doc_id: str,
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> int: ...

    def delete_document(self, namespace: str, doc_id: str) -> int: ...

    def list_doc_ids(self, namespace: str) -> set[str]: ...

    def clear_namespace(self, namespace: str) -> None: ...

    def clear_non_published_seen_jobs(self) -> int: ...

    def query_dense(
        self, namespace: str, query_vector: list[float], top_k: int
    ) -> list[tuple[DocumentChunk, float]]: ...

    def filter_seen_jobs(self, jobs: list[JobPosting]) -> set[str]: ...

    def mark_jobs_seen(
        self,
        jobs: list[JobPosting],
        statuses: dict[str, str],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None: ...

    def get_stats(self) -> IndexStats: ...
