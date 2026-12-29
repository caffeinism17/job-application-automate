from __future__ import annotations

import math
import re
from collections import Counter

from job_agent.models import DocumentChunk, JobPosting, RetrievedChunk
from job_agent.rag.embeddings import EmbeddingProvider
from job_agent.rag.store_base import NAMESPACE_GITHUB, NAMESPACE_RESUME, VectorStore

# Preserves tech tokens such as c++, c#, node.js, next.js, fastapi, gpt-4o, k8s.
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "you",
        "your",
        "are",
        "our",
        "will",
        "have",
        "has",
        "about",
        "into",
        "more",
        "work",
        "team",
        "role",
        "experience",
        "years",
        "strong",
        "ability",
        "using",
        "build",
        "building",
        "design",
        "develop",
        "singapore",
        "job",
        "description",
        "requirements",
        "responsibilities",
        "preferred",
        "bonus",
        "including",
        "across",
        "within",
        "their",
        "what",
        "who",
    }
)


def tokenize_tech(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tok = raw.strip("._-")
        if len(tok) >= 2 and tok not in _STOPWORDS:
            tokens.append(tok)
    return tokens


def compute_bm25_scores(
    query_tokens: list[str],
    docs: list[str],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    if not docs or not query_tokens:
        return [0.0] * len(docs)

    tokenized_docs = [tokenize_tech(d) for d in docs]
    doc_lens = [len(d) for d in tokenized_docs]
    avg_dl = (sum(doc_lens) / len(docs)) if docs else 1.0
    avg_dl = max(avg_dl, 1.0)

    term_freqs = [Counter(d) for d in tokenized_docs]
    unique_query_terms = list(dict.fromkeys(query_tokens))
    df: dict[str, int] = {
        term: sum(1 for tf in term_freqs if term in tf) for term in unique_query_terms
    }

    n_docs = len(docs)
    scores: list[float] = []
    for tf, dl in zip(term_freqs, doc_lens, strict=True):
        score = 0.0
        for term in unique_query_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            doc_freq = df[term]
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * dl / avg_dl)
            score += idf * (freq * (k1 + 1.0)) / denom
        scores.append(score)
    return scores


def job_to_query_text(job: JobPosting) -> str:
    skills_str = ", ".join(job.skills[:20])
    desc_excerpt = job.description[:3500]
    parts = [f"Role: {job.title} at {job.company}"]
    if skills_str:
        parts.append(f"Skills: {skills_str}")
    parts.append(desc_excerpt)
    return "\n".join(parts)


def fuse_rrf(
    candidates: list[tuple[DocumentChunk, float]],
    query_tokens: list[str],
    top_k: int,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Fuse dense vector ranking with in-memory BM25 ranking using Reciprocal Rank Fusion."""
    if not candidates or top_k <= 0:
        return []

    dense_sorted = sorted(candidates, key=lambda x: x[1], reverse=True)
    dense_rank = {chunk.chunk_id: rank for rank, (chunk, _) in enumerate(dense_sorted, start=1)}

    docs_text = [f"{c.source_name} {c.section_title} {c.content}" for c, _ in dense_sorted]
    bm25_scores = compute_bm25_scores(query_tokens, docs_text)
    bm25_map = {
        chunk.chunk_id: score for (chunk, _), score in zip(dense_sorted, bm25_scores, strict=True)
    }
    bm25_sorted = sorted(dense_sorted, key=lambda x: bm25_map[x[0].chunk_id], reverse=True)
    bm25_rank = {chunk.chunk_id: rank for rank, (chunk, _) in enumerate(bm25_sorted, start=1)}

    fused: list[RetrievedChunk] = []
    for chunk, dense_score in dense_sorted:
        bm25_score = bm25_map[chunk.chunk_id]
        rrf_score = 1.0 / (rrf_k + dense_rank[chunk.chunk_id])
        if bm25_score > 0.0:
            rrf_score += 1.0 / (rrf_k + bm25_rank[chunk.chunk_id])
        fused.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                source_type=chunk.source_type,
                source_name=chunk.source_name,
                section_title=chunk.section_title,
                content=chunk.content,
                dense_score=dense_score,
                bm25_score=bm25_score,
                rrf_score=rrf_score,
                metadata=chunk.metadata,
            )
        )

    fused.sort(key=lambda item: (item.rrf_score, item.dense_score), reverse=True)
    return fused[:top_k]


class HybridRetriever:
    """Source-balanced Hybrid RAG retriever (Pinecone/SQLite dense + BM25 RRF)."""

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        fetch_k: int = 20,
        top_k_resume: int = 6,
        top_k_github: int = 6,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.fetch_k = fetch_k
        self.top_k_resume = top_k_resume
        self.top_k_github = top_k_github

    def retrieve_for_text(
        self, query_text: str, *, top_k_resume: int | None = None, top_k_github: int | None = None
    ) -> tuple[list[RetrievedChunk], float, list[float]]:
        query_vector = self.embedder.embed_query(query_text)
        query_tokens = tokenize_tech(query_text)

        k_res = self.top_k_resume if top_k_resume is None else top_k_resume
        k_git = self.top_k_github if top_k_github is None else top_k_github

        resume_dense = self.store.query_dense(NAMESPACE_RESUME, query_vector, self.fetch_k)
        github_dense = self.store.query_dense(NAMESPACE_GITHUB, query_vector, self.fetch_k)

        resume_hits = fuse_rrf(resume_dense, query_tokens, top_k=k_res)
        github_hits = fuse_rrf(github_dense, query_tokens, top_k=k_git)

        all_dense_scores = sorted(
            [s for _, s in resume_dense] + [s for _, s in github_dense],
            reverse=True,
        )
        top5 = all_dense_scores[:5]
        rag_similarity = float(sum(top5) / len(top5)) if top5 else 0.0

        return resume_hits + github_hits, rag_similarity, query_vector

    def retrieve_for_job(self, job: JobPosting) -> tuple[list[RetrievedChunk], float, list[float]]:
        return self.retrieve_for_text(job_to_query_text(job))
