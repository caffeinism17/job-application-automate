from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Literal

from job_agent.agent.evaluator import GeminiMatchEvaluator, MatchEvaluator
from job_agent.agent.filters import apply_hard_filters, deduplicate_jobs
from job_agent.agent.packet_generator import GeminiPacketGenerator, PacketGenerator
from job_agent.config import AppSettings
from job_agent.ingest.gdrive_resume import ingest_resume
from job_agent.ingest.github_repos import GitHubRepoIngester
from job_agent.models import IndexStats, IngestResult, JobPosting, PublishedMatch, RunStats
from job_agent.publisher.github_issues import GitHubIssuePublisher, write_dry_run_packet
from job_agent.rag.embeddings import EmbeddingProvider, GeminiEmbeddingProvider
from job_agent.rag.pinecone_store import PineconeVectorStore
from job_agent.rag.retriever import HybridRetriever
from job_agent.rag.sqlite_store import SQLiteVectorStore
from job_agent.rag.store_base import (
    NAMESPACE_GITHUB,
    NAMESPACE_RESUME,
    NAMESPACE_SEEN_JOBS,
    VectorStore,
)
from job_agent.sources.adzuna import AdzunaSource
from job_agent.sources.ats import ATSSource
from job_agent.sources.base import JobSource
from job_agent.sources.jobspy_source import JobSpySource
from job_agent.sources.jsearch import JSearchSource
from job_agent.sources.mcf import MyCareersFutureSource

logger = logging.getLogger(__name__)


def build_store(settings: AppSettings) -> VectorStore:
    if settings.vector_backend == "pinecone":
        return PineconeVectorStore(
            api_key=settings.pinecone_api_key,
            index_name=settings.pinecone_index_name,
            dimension=settings.embedding_dimensions,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        )
    return SQLiteVectorStore(db_path=settings.local_state_db)


def build_embedder(settings: AppSettings) -> EmbeddingProvider:
    return GeminiEmbeddingProvider(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        dimensions=settings.embedding_dimensions,
    )


def _append_step_summary(settings: AppSettings, markdown: str) -> None:
    if not settings.github_step_summary:
        return
    summary_path = Path(settings.github_step_summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("a", encoding="utf-8") as fh:
        fh.write(markdown.rstrip() + "\n\n")


def _format_vectordb_summary(
    action: str,
    stats: IndexStats,
    results: list[IngestResult] | None = None,
    cleared_non_published_seen: int = 0,
) -> str:
    lines = [
        f"## Vector DB Manager — `{action}`",
        f"- **Backend:** `{stats.backend}`",
        f"- **Total vectors:** `{stats.total_vectors}`",
    ]
    if cleared_non_published_seen > 0:
        lines.append(
            f"- **Non-published `seen_jobs` cleared for re-scoring:** `{cleared_non_published_seen}`"
        )
    lines.extend(
        [
            "",
            "| Namespace | Vectors |",
            "| :--- | :---: |",
        ]
    )
    for ns, count in stats.namespaces.items():
        lines.append(f"| `{ns}` | {count} |")

    if results:
        lines.extend(
            [
                "",
                "### Ingestion Results",
                "| Namespace | Scanned | Indexed | Skipped | Deleted | Chunks Upserted | Errors |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for r in results:
            lines.append(
                f"| `{r.namespace}` | {r.scanned} | {r.indexed} | {r.skipped_unchanged} | "
                f"{r.deleted} | {r.chunks_upserted} | {len(r.errors)} |"
            )
    return "\n".join(lines)


def _format_run_summary(stats: RunStats, dry_run: bool) -> str:
    mode = "DRY RUN" if dry_run else "LIVE"
    lines = [
        f"## Job Hunt Summary ({mode})",
        "",
        "| Metric | Count |",
        "| :--- | :---: |",
        f"| Fetched total | {stats.fetched_total} |",
        f"| Skipped (already seen) | {stats.skipped_seen} |",
        f"| Filtered out (Stage 1) | {stats.filtered_out} |",
        f"| Below RAG similarity | {stats.rag_below_threshold} |",
        f"| Gemini evaluated | {stats.llm_evaluated} |",
        f"| Shortlisted | {stats.shortlisted} |",
        f"| Published packets | {stats.published} |",
    ]
    if stats.fetched_by_source:
        src_parts = ", ".join(f"`{k}`: {v}" for k, v in stats.fetched_by_source.items())
        lines.append(f"\n**Sources:** {src_parts}")

    if stats.matches:
        lines.extend(
            [
                "",
                "### Published Matches",
                "| Score | Company | Role | Work Auth | Link |",
                "| :---: | :--- | :--- | :--- | :--- |",
            ]
        )
        for m in stats.matches:
            link = (
                f"[Issue #{m.issue_number}]({m.issue_url})"
                if m.issue_url
                else f"`{m.dry_run_path}`"
            )
            lines.append(
                f"| **{m.evaluation.overall_score}** | {m.job.company} | {m.job.title} | "
                f"`{m.evaluation.work_auth_flag}` | {link} |"
            )

    if stats.errors:
        lines.extend(["", "### Warnings / Errors"])
        for err in stats.errors[:20]:
            lines.append(f"- {err}")

    return "\n".join(lines)


def run_vector_db_action(
    settings: AppSettings,
    action: Literal["sync", "rebuild", "stats", "reset_seen_jobs"],
    *,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
) -> tuple[IndexStats, list[IngestResult]]:
    """Manage Pinecone / SQLite vector store lifecycle (Workflow 1)."""
    prefs = settings.load_preferences()
    vec_store = store or build_store(settings)
    vec_store.ensure_ready()

    if action == "stats":
        stats = vec_store.get_stats()
        _append_step_summary(settings, _format_vectordb_summary(action, stats))
        return stats, []

    if action == "reset_seen_jobs":
        vec_store.clear_namespace(NAMESPACE_SEEN_JOBS)
        stats = vec_store.get_stats()
        _append_step_summary(settings, _format_vectordb_summary(action, stats))
        return stats, []

    rebuild = action == "rebuild"
    if rebuild:
        logger.info("Rebuilding namespaces '%s' and '%s'...", NAMESPACE_RESUME, NAMESPACE_GITHUB)
        vec_store.clear_namespace(NAMESPACE_RESUME)
        vec_store.clear_namespace(NAMESPACE_GITHUB)

    emb = embedder or build_embedder(settings)

    resume_result = ingest_resume(
        store=vec_store,
        embedder=emb,
        resume_dir=settings.resume_dir,
        gdrive_service_account_json=settings.gdrive_service_account_json,
        gdrive_folder_id=settings.gdrive_folder_id,
        rebuild=rebuild,
    )

    gh_username = settings.resolve_github_username(prefs)
    gh_ingester = GitHubRepoIngester(
        username=gh_username,
        config=prefs.github_showcase,
        github_token=settings.github_token,
    )
    repo_result = gh_ingester.ingest(vec_store, emb, rebuild=rebuild)

    results = [resume_result, repo_result]
    cleared_seen = 0
    if rebuild or any(r.indexed > 0 or r.deleted > 0 for r in results):
        cleared_seen = vec_store.clear_non_published_seen_jobs()
        if cleared_seen > 0:
            logger.info(
                "Cleared %d non-published seen_jobs entries for re-scoring on next Job Hunt run.",
                cleared_seen,
            )

    stats = vec_store.get_stats()
    _append_step_summary(
        settings,
        _format_vectordb_summary(action, stats, results, cleared_non_published_seen=cleared_seen),
    )
    return stats, results


def run_job_hunter(
    settings: AppSettings,
    *,
    dry_run: bool = False,
    max_issues: int | None = None,
    min_score: int | None = None,
    skip_jobspy: bool = False,
    store: VectorStore | None = None,
    embedder: EmbeddingProvider | None = None,
    evaluator: MatchEvaluator | None = None,
    packet_generator: PacketGenerator | None = None,
    sources: list[JobSource] | None = None,
    publisher: GitHubIssuePublisher | None = None,
) -> RunStats:
    """Run the daily Singapore job discovery, Hybrid RAG, Gemini evaluation, and publishing pipeline."""
    prefs = settings.load_preferences()
    sources_cfg = settings.load_sources()
    scoring = prefs.scoring

    effective_max_issues = scoring.max_issues_per_run if max_issues is None else max_issues
    effective_min_score = scoring.min_llm_score if min_score is None else min_score

    vec_store = store or build_store(settings)
    vec_store.ensure_ready()
    emb = embedder or build_embedder(settings)
    retriever = HybridRetriever(
        store=vec_store,
        embedder=emb,
        fetch_k=scoring.pinecone_fetch_k,
        top_k_resume=scoring.top_k_resume,
        top_k_github=scoring.top_k_github,
    )
    eval_agent = evaluator or GeminiMatchEvaluator(
        api_key=settings.gemini_api_key,
        model=settings.gemini_eval_model,
        fallback_model=settings.gemini_fallback_model,
    )
    writer_agent = packet_generator or GeminiPacketGenerator(
        api_key=settings.gemini_api_key,
        model=settings.gemini_writer_model,
        fallback_model=settings.gemini_fallback_model,
    )

    active_sources: list[JobSource] = (
        sources
        if sources is not None
        else [
            MyCareersFutureSource(sources_cfg.mycareersfuture),
            ATSSource(sources_cfg.ats, location_keywords=prefs.filters.location_keywords),
            AdzunaSource(
                sources_cfg.adzuna,
                app_id=settings.adzuna_app_id,
                app_key=settings.adzuna_app_key,
            ),
            JSearchSource(
                sources_cfg.jsearch,
                rapidapi_key=settings.rapidapi_key,
            ),
            JobSpySource(sources_cfg.jobspy, enabled_override=not skip_jobspy),
        ]
    )

    stats = RunStats()
    raw_jobs: list[JobPosting] = []
    for src in active_sources:
        try:
            fetched = src.fetch()
            stats.fetched_by_source[src.name] = len(fetched)
            raw_jobs.extend(fetched)
        except Exception as exc:
            msg = f"Source '{src.name}' failed: {exc}"
            logger.warning(msg)
            stats.errors.append(msg)

    stats.fetched_total = len(raw_jobs)
    unique_jobs = deduplicate_jobs(raw_jobs)

    # Stage 1a: Hard Singapore filters & work-auth detection (in-memory, $0 network/RU cost).
    filtered_jobs, dropped = apply_hard_filters(unique_jobs, prefs)
    stats.filtered_out = len(dropped)
    stats.filter_reasons = dict(Counter(reason for _, reason in dropped))

    # Stage 1b: Filter out already-seen jobs via O(1) lookup against seen_jobs.
    seen_uids = vec_store.filter_seen_jobs(filtered_jobs)
    unseen_jobs = [j for j in filtered_jobs if j.job_uid not in seen_uids]
    stats.skipped_seen = len(filtered_jobs) - len(unseen_jobs)

    # Stage 2: Hybrid RAG retrieval & similarity pre-filter.
    rag_passed: list[tuple[JobPosting, list, float, list[float]]] = []
    seen_to_record: dict[str, JobPosting] = {}
    seen_statuses: dict[str, str] = {}
    seen_embeddings: dict[str, list[float]] = {}

    for job in unseen_jobs:
        try:
            chunks, rag_sim, q_vec = retriever.retrieve_for_job(job)
        except Exception as exc:
            msg = f"RAG retrieval failed for {job.job_uid}: {exc}"
            logger.warning(msg)
            stats.errors.append(msg)
            continue
        seen_embeddings[job.job_uid] = q_vec
        if rag_sim < scoring.min_rag_similarity:
            stats.rag_below_threshold += 1
            seen_to_record[job.job_uid] = job
            seen_statuses[job.job_uid] = "below_rag"
            continue
        rag_passed.append((job, chunks, rag_sim, q_vec))

    rag_passed.sort(key=lambda item: item[2], reverse=True)
    stats.rag_candidates = len(rag_passed)

    # Stage 3: Gemini structured evaluation (capped to protect quota).
    evaluated: list[tuple[JobPosting, list, float, object]] = []
    for job, chunks, rag_sim, _ in rag_passed[: scoring.max_llm_evals_per_run]:
        try:
            evaluation = eval_agent.evaluate(job, chunks)
            stats.llm_evaluated += 1
            if prefs.filters.require_sponsorship and evaluation.work_auth_flag in {
                "sc_pr_only",
                "no_sponsorship",
            }:
                reason = f"llm_work_auth_{evaluation.work_auth_flag}"
                stats.filtered_out += 1
                stats.filter_reasons[reason] = stats.filter_reasons.get(reason, 0) + 1
                seen_to_record[job.job_uid] = job
                seen_statuses[job.job_uid] = f"work_auth_{evaluation.work_auth_flag}"
                continue
            evaluated.append((job, chunks, rag_sim, evaluation))
            # Only cache below-threshold rejections now; shortlisted jobs are marked seen
            # only once published so overflow / failed publishes roll over to the next run.
            if evaluation.overall_score < effective_min_score:
                seen_to_record[job.job_uid] = job
                seen_statuses[job.job_uid] = f"score:{evaluation.overall_score}"
        except Exception as exc:
            msg = f"Gemini eval failed for {job.job_uid}: {exc}"
            logger.warning(msg)
            stats.errors.append(msg)

    shortlisted = [
        item
        for item in evaluated
        if item[3].overall_score >= effective_min_score  # type: ignore[attr-defined]
    ]
    shortlisted.sort(key=lambda item: item[3].overall_score, reverse=True)  # type: ignore[attr-defined]
    stats.shortlisted = len(shortlisted)
    to_publish = shortlisted[:effective_max_issues]

    # Stage 4: Grounded packet generation & publishing.
    issue_publisher = publisher
    if not dry_run and issue_publisher is None and to_publish:
        issue_publisher = GitHubIssuePublisher(
            repo=settings.resolve_issues_repo(),
            token=settings.resolve_issues_token(),
        )

    for job, chunks, rag_sim, evaluation in to_publish:
        try:
            packet = writer_agent.generate(job, chunks, evaluation)  # type: ignore[arg-type]
            match = PublishedMatch(
                job=job,
                rag_similarity=rag_sim,
                evaluation=evaluation,  # type: ignore[arg-type]
                packet=packet,
            )
            if dry_run:
                path = write_dry_run_packet(
                    settings.dry_run_dir,
                    job,
                    evaluation,  # type: ignore[arg-type]
                    packet,
                    rag_sim,
                )
                match.dry_run_path = str(path)
            else:
                assert issue_publisher is not None
                issue_num, issue_url = issue_publisher.publish(
                    job,
                    evaluation,  # type: ignore[arg-type]
                    packet,
                    rag_sim,
                    high_match_threshold=scoring.high_match_score,
                )
                match.issue_number = issue_num
                match.issue_url = issue_url
                seen_to_record[job.job_uid] = job
                seen_statuses[job.job_uid] = f"published:#{issue_num}"

            stats.matches.append(match)
            stats.published += 1
        except Exception as exc:
            msg = f"Packet/publish failed for {job.job_uid}: {exc}"
            logger.warning(msg)
            stats.errors.append(msg)

    # Record published & rejected (below-RAG / below-score) jobs.
    # Shortlisted overflow and errored jobs remain eligible for the next run.
    if not dry_run and seen_to_record:
        vec_store.mark_jobs_seen(
            list(seen_to_record.values()),
            seen_statuses,
            embeddings=seen_embeddings,
        )

    _append_step_summary(settings, _format_run_summary(stats, dry_run=dry_run))
    return stats
