from __future__ import annotations

import math
from typing import Any

from job_agent.models import DocumentChunk, JobPosting
from job_agent.rag.chunker import chunk_document
from job_agent.rag.pinecone_store import PineconeVectorStore
from job_agent.rag.retriever import HybridRetriever, fuse_rrf, tokenize_tech
from job_agent.rag.sqlite_store import SQLiteVectorStore
from job_agent.rag.store_base import NAMESPACE_GITHUB, NAMESPACE_RESUME, NAMESPACE_SEEN_JOBS
from job_agent.sources.base import make_dedup_key


class FakeEmbedder:
    """Deterministic keyword-hash embedder for offline tests."""

    dimensions = 8

    _KEYWORDS = [
        "python",
        "rag",
        "pinecone",
        "fastapi",
        "llm",
        "gemini",
        "react",
        "typescript",
    ]

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if kw in lowered else 0.05 for kw in self._KEYWORDS]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> list[list[float]]:
        del titles
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class FakePineconeIndex:
    """Minimal in-memory fake matching Pinecone Serverless Index API."""

    def __init__(self) -> None:
        self.data: dict[str, dict[str, dict[str, Any]]] = {}
        self.list_prefixes: list[tuple[str, str | None]] = []
        self.deleted_batches: list[tuple[str, list[str]]] = []
        self.fetch_batch_sizes: list[int] = []

    def upsert(self, vectors: list[dict[str, Any]], namespace: str = "") -> None:
        ns = self.data.setdefault(namespace, {})
        for v in vectors:
            ns[v["id"]] = {"id": v["id"], "values": v["values"], "metadata": v["metadata"]}

    def fetch(self, ids: list[str], namespace: str = "") -> dict[str, Any]:
        self.fetch_batch_sizes.append(len(ids))
        ns = self.data.get(namespace, {})
        return {"vectors": {i: ns[i] for i in ids if i in ns}}

    def list(self, prefix: str | None = None, namespace: str = ""):
        self.list_prefixes.append((namespace, prefix))
        ns = self.data.get(namespace, {})
        matched = sorted(k for k in ns if prefix is None or k.startswith(prefix))
        for i in range(0, len(matched), 2):
            yield matched[i : i + 2]

    def delete(
        self,
        ids: list[str] | None = None,
        delete_all: bool = False,
        namespace: str = "",
        **_kwargs: Any,
    ) -> None:
        if _kwargs.get("filter") is not None:
            raise AssertionError("Pinecone Serverless does not support delete(filter=...)!")
        ns = self.data.setdefault(namespace, {})
        if delete_all:
            ns.clear()
            return
        if ids:
            self.deleted_batches.append((namespace, list(ids)))
            for i in ids:
                ns.pop(i, None)

    def query(
        self,
        vector: list[float],
        top_k: int,
        namespace: str = "",
        include_metadata: bool = True,
    ) -> dict[str, Any]:
        ns = self.data.get(namespace, {})
        scored = []
        for rec in ns.values():
            score = sum(a * b for a, b in zip(vector, rec["values"], strict=True))
            scored.append(
                {
                    "id": rec["id"],
                    "score": score,
                    "metadata": rec["metadata"] if include_metadata else {},
                }
            )
        scored.sort(key=lambda x: x["score"], reverse=True)
        return {"matches": scored[:top_k]}

    def describe_index_stats(self) -> dict[str, Any]:
        namespaces = {ns: {"vector_count": len(vals)} for ns, vals in self.data.items()}
        total = sum(len(v) for v in self.data.values())
        return {"namespaces": namespaces, "total_vector_count": total}


def _sample_job(
    uid: str = "mcf:1", company: str = "Acme SG", title: str = "AI Engineer"
) -> JobPosting:
    return JobPosting(
        job_uid=uid,
        source="mcf",
        source_job_id=uid,
        company=company,
        title=title,
        location="Singapore",
        description="Build RAG LLM pipelines using Python, FastAPI, Gemini, and Pinecone.",
        apply_url="https://example.com/apply",
        dedup_key=make_dedup_key(company, title),
    )


def test_chunk_document_preserves_sections_and_ids() -> None:
    text = """# Profile
Senior AI engineer in Singapore.

## Experience
Built RAG pipelines with Pinecone and FastAPI.

## Skills
Python, TypeScript, Go, Docker
"""
    chunks = chunk_document(
        doc_id="gdrive:abc",
        source_type="resume",
        source_name="resume.md",
        text=text,
    )
    assert len(chunks) == 3
    assert [c.chunk_id for c in chunks] == [
        "gdrive:abc#chunk-0000",
        "gdrive:abc#chunk-0001",
        "gdrive:abc#chunk-0002",
    ]
    assert chunks[1].section_title == "Experience"
    assert "Pinecone" in chunks[1].content


def test_sqlite_store_incremental_hash_query_and_seen_jobs(tmp_path) -> None:
    store = SQLiteVectorStore(tmp_path / "state.db")
    store.ensure_ready()
    embedder = FakeEmbedder()

    chunks = chunk_document(
        doc_id="resume:main",
        source_type="resume",
        source_name="resume.md",
        text="## Experience\nPython FastAPI RAG Pinecone Gemini",
        content_hash="hash-v1",
    )
    vecs = embedder.embed_documents([c.content for c in chunks])
    assert store.upsert_document(NAMESPACE_RESUME, "resume:main", chunks, vecs) == 1
    assert store.get_document_hash(NAMESPACE_RESUME, "resume:main") == "hash-v1"
    assert store.list_doc_ids(NAMESPACE_RESUME) == {"resume:main"}

    hits = store.query_dense(NAMESPACE_RESUME, embedder.embed_query("Python RAG Pinecone"), top_k=5)
    assert len(hits) == 1
    assert hits[0][1] > 0.75

    job = _sample_job()
    assert store.filter_seen_jobs([job]) == set()
    store.mark_jobs_seen([job], {job.job_uid: "published:#1"})
    assert store.filter_seen_jobs([job]) == {job.job_uid}

    # Same company+title from a different source should also be detected via dedup_key.
    dup = _sample_job(uid="ats:greenhouse:acme:99", company="Acme SG Pte Ltd", title="AI Engineer")
    assert dup.job_uid in store.filter_seen_jobs([dup])

    stats = store.get_stats()
    assert stats.namespaces[NAMESPACE_RESUME] == 1
    assert stats.namespaces[NAMESPACE_SEEN_JOBS] == 2

    store.clear_namespace(NAMESPACE_SEEN_JOBS)
    assert store.filter_seen_jobs([job]) == set()
    store.close()


def test_pinecone_store_uses_serverless_prefix_delete_and_namespaces() -> None:
    fake_index = FakePineconeIndex()
    store = PineconeVectorStore(api_key="", index=fake_index, dimension=8)
    embedder = FakeEmbedder()

    long_text = (
        "## Section A\n"
        + ("Python RAG Pinecone. " * 20)
        + "\n\n## Section B\nFastAPI LLM\n\n## Section C\nGemini"
    )
    chunks = chunk_document(
        doc_id="repo:alice/rag-app",
        source_type="github_repo",
        source_name="alice/rag-app",
        text=long_text,
        content_hash="snap-1",
        metadata={"repo_url": "https://github.com/alice/rag-app"},
    )
    vecs = embedder.embed_documents([c.content for c in chunks])
    assert store.upsert_document(NAMESPACE_GITHUB, "repo:alice/rag-app", chunks, vecs) == 3
    assert store.get_document_hash(NAMESPACE_GITHUB, "repo:alice/rag-app") == "snap-1"
    assert store.list_doc_ids(NAMESPACE_GITHUB) == {"repo:alice/rag-app"}

    # Verify deleting uses prefix list + delete(ids=...), never metadata filter.
    deleted = store.delete_document(NAMESPACE_GITHUB, "repo:alice/rag-app")
    assert deleted == 3
    assert (NAMESPACE_GITHUB, "repo:alice/rag-app#") in fake_index.list_prefixes
    assert store.list_doc_ids(NAMESPACE_GITHUB) == set()

    # Seen jobs lookup and clear namespace.
    job = _sample_job()
    store.mark_jobs_seen([job], {job.job_uid: "score:45"})
    assert store.filter_seen_jobs([job]) == {job.job_uid}
    store.clear_namespace(NAMESPACE_SEEN_JOBS)
    assert store.filter_seen_jobs([job]) == set()


def test_pinecone_filter_seen_jobs_chunks_fetch_batches() -> None:
    fake_index = FakePineconeIndex()
    store = PineconeVectorStore(api_key="", index=fake_index, dimension=8)
    jobs = [
        _sample_job(uid=f"mcf:{i}", company=f"Company {i}", title=f"Engineer {i}")
        for i in range(100)
    ]
    store.mark_jobs_seen([jobs[0]], {jobs[0].job_uid: "published:#1"})
    seen = store.filter_seen_jobs(jobs)
    assert seen == {jobs[0].job_uid}
    # 100 jobs -> 200 unique keys (uid + dedup) -> batches of 80, 80, 40.
    assert fake_index.fetch_batch_sizes == [80, 80, 40]
    assert all(size <= 80 for size in fake_index.fetch_batch_sizes)


def test_clear_non_published_seen_jobs_preserves_published(tmp_path) -> None:
    pub = _sample_job(uid="ats:pub", company="Pub Corp", title="AI Engineer")
    low = _sample_job(uid="ats:low", company="Low Corp", title="Backend Engineer")
    below_rag = _sample_job(uid="ats:rag", company="Rag Corp", title="Full Stack Engineer")
    statuses = {
        pub.job_uid: "published:#1",
        low.job_uid: "score:62",
        below_rag.job_uid: "below_rag",
    }

    # SQLite backend
    sqlite_store = SQLiteVectorStore(tmp_path / "state.db")
    sqlite_store.ensure_ready()
    sqlite_store.mark_jobs_seen([pub, low, below_rag], statuses)
    assert sqlite_store.clear_non_published_seen_jobs() == 4
    assert sqlite_store.filter_seen_jobs([pub, low, below_rag]) == {pub.job_uid}
    sqlite_store.close()

    # Pinecone backend
    fake_index = FakePineconeIndex()
    pinecone_store = PineconeVectorStore(api_key="", index=fake_index, dimension=8)
    pinecone_store.mark_jobs_seen([pub, low, below_rag], statuses)
    assert pinecone_store.clear_non_published_seen_jobs() == 4
    assert pinecone_store.filter_seen_jobs([pub, low, below_rag]) == {pub.job_uid}


def test_hybrid_retriever_balances_sources_and_rrf_boosts_keywords(tmp_path) -> None:
    store = SQLiteVectorStore(tmp_path / "state.db")
    store.ensure_ready()
    embedder = FakeEmbedder()

    r_chunks = chunk_document(
        doc_id="resume:1",
        source_type="resume",
        source_name="resume.md",
        text="## Experience\nPython FastAPI RAG Pinecone Gemini\n\n## Other\nReact TypeScript UI",
    )
    g_chunks = chunk_document(
        doc_id="repo:me/rag",
        source_type="github_repo",
        source_name="me/rag",
        text="## README\nBuilt hybrid BM25 + Pinecone RAG engine in Python FastAPI",
    )
    store.upsert_document(
        NAMESPACE_RESUME,
        "resume:1",
        r_chunks,
        embedder.embed_documents([c.content for c in r_chunks]),
    )
    store.upsert_document(
        NAMESPACE_GITHUB,
        "repo:me/rag",
        g_chunks,
        embedder.embed_documents([c.content for c in g_chunks]),
    )

    retriever = HybridRetriever(store, embedder, fetch_k=10, top_k_resume=1, top_k_github=1)
    hits, avg_sim, _ = retriever.retrieve_for_job(_sample_job())
    assert len(hits) == 2
    assert {h.source_type for h in hits} == {"resume", "github_repo"}
    assert avg_sim > 0.55

    # Pure lexical test: BM25 boosts exact tech token match inside RRF.
    c1 = DocumentChunk(
        chunk_id="c1",
        doc_id="d1",
        source_type="resume",
        source_name="r",
        chunk_index=0,
        content="Built microservices with Java Spring",
        content_hash="h",
    )
    c2 = DocumentChunk(
        chunk_id="c2",
        doc_id="d1",
        source_type="resume",
        source_name="r",
        chunk_index=1,
        content="Shipped C++ and FastAPI RAG pipeline with Pinecone",
        content_hash="h",
    )
    fused = fuse_rrf([(c1, 0.80), (c2, 0.78)], tokenize_tech("C++ FastAPI Pinecone RAG"), top_k=2)
    assert fused[0].chunk_id == "c2"
    store.close()
