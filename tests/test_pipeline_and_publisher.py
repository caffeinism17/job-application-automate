from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from job_agent.agent.evaluator import (
    GeminiMatchEvaluator,
    is_retryable_gemini_error,
    is_transient_overload_error,
    parse_retry_delay_seconds,
)
from job_agent.config import AppSettings
from job_agent.models import (
    ApplicationPacket,
    JobPosting,
    MatchEvaluation,
    MatchSubscores,
    RepoMatch,
    ResumeBulletSuggestion,
    RetrievedChunk,
    ScreeningQA,
)
from job_agent.pipeline import run_job_hunter, run_vector_db_action
from job_agent.publisher.github_issues import compute_labels, render_issue_body
from job_agent.publisher.pii import scrub_pii
from job_agent.rag.chunker import chunk_document
from job_agent.rag.sqlite_store import SQLiteVectorStore
from job_agent.rag.store_base import NAMESPACE_GITHUB, NAMESPACE_RESUME
from job_agent.sources.base import make_dedup_key
from tests.test_rag_and_stores import FakeEmbedder


class FakeSource:
    name = "ats"

    def __init__(self, jobs: list[JobPosting]) -> None:
        self._jobs = jobs

    def fetch(self) -> list[JobPosting]:
        return self._jobs


class FakeEvaluator:
    def __init__(self, score_map: dict[str, int]) -> None:
        self.score_map = score_map

    def evaluate(self, job: JobPosting, evidence_chunks: list[RetrievedChunk]) -> MatchEvaluation:
        del evidence_chunks
        score = self.score_map.get(job.job_uid, 50)
        verdict = "strong_match" if score >= 85 else ("good_match" if score >= 70 else "weak_match")
        return MatchEvaluation(
            overall_score=score,
            subscores=MatchSubscores(
                skills_match=score,
                experience_match=score,
                ai_domain_fit=score,
                project_relevance=score,
            ),
            verdict=verdict,
            work_auth_flag=job.work_auth_flag,
            matched_skills=["Python", "RAG", "Pinecone"],
            missing_skills_or_gaps=["Kubernetes"],
            recommended_repos=[
                RepoMatch(
                    repo_name="alice/sg-rag-agent",
                    repo_url="https://github.com/alice/sg-rag-agent",
                    relevance_reason="Hybrid RAG pipeline",
                    talking_point="Built BM25 + dense RRF search.",
                )
            ],
            rationale="Strong fit on Python RAG engineering.",
        )


class FakePacketGenerator:
    def generate(
        self,
        job: JobPosting,
        evidence_chunks: list[RetrievedChunk],
        evaluation: MatchEvaluation,
    ) -> ApplicationPacket:
        del job, evidence_chunks, evaluation
        return ApplicationPacket(
            cover_letter="Dear Hiring Team, contact me via email (not +65 9123 4567).",
            tailored_summary="AI Application Engineer building grounded RAG systems in Singapore 123456.",
            resume_suggestions=[
                ResumeBulletSuggestion(
                    section="Experience",
                    suggestion="Highlight Pinecone Serverless hybrid RRF retrieval.",
                    grounded_in="[RESUME:resume.md | Experience]",
                )
            ],
            repo_showcase=[
                RepoMatch(
                    repo_name="alice/sg-rag-agent",
                    repo_url="https://github.com/alice/sg-rag-agent",
                    relevance_reason="Production RAG architecture",
                    talking_point="Used Gemini embeddings and prefix-based serverless indexing.",
                )
            ],
            screening_qa=[
                ScreeningQA(
                    question="Tell us about an AI system you built.",
                    answer="Built sg-rag-agent with hybrid BM25 + Pinecone retrieval.",
                    grounded_in="[REPO:alice/sg-rag-agent | README]",
                )
            ],
            grounding_sources=[
                "[RESUME:resume.md | Experience]",
                "[REPO:alice/sg-rag-agent | README]",
            ],
            honest_gaps=["Limited production Kubernetes experience."],
        )


class FakePublisher:
    def __init__(self) -> None:
        self.published: list[tuple[str, list[str], str]] = []

    def publish(
        self,
        job: JobPosting,
        evaluation: MatchEvaluation,
        packet: ApplicationPacket,
        rag_similarity: float,
        *,
        high_match_threshold: int = 85,
    ) -> tuple[int, str]:
        labels = compute_labels(job, evaluation, high_match_threshold=high_match_threshold)
        body = render_issue_body(job, evaluation, packet, rag_similarity)
        num = len(self.published) + 1
        self.published.append((job.job_uid, labels, body))
        return num, f"https://github.com/alice/repo/issues/{num}"


def _seed_store(store: SQLiteVectorStore, embedder: FakeEmbedder) -> None:
    r_chunks = chunk_document(
        doc_id="resume:main",
        source_type="resume",
        source_name="resume.md",
        text="## Experience\nPython FastAPI RAG Pinecone Gemini LLM Singapore",
    )
    g_chunks = chunk_document(
        doc_id="repo:alice/sg-rag-agent",
        source_type="github_repo",
        source_name="alice/sg-rag-agent",
        text="## README\nPython RAG Pinecone Gemini FastAPI",
        metadata={"repo_url": "https://github.com/alice/sg-rag-agent"},
    )
    store.upsert_document(
        NAMESPACE_RESUME,
        "resume:main",
        r_chunks,
        embedder.embed_documents([c.content for c in r_chunks]),
    )
    store.upsert_document(
        NAMESPACE_GITHUB,
        "repo:alice/sg-rag-agent",
        g_chunks,
        embedder.embed_documents([c.content for c in g_chunks]),
    )


def test_pii_scrubber_redacts_sg_identifiers() -> None:
    raw = (
        "NRIC S1234567A, phone +65 9123 4567, backup 87654321, postal Singapore 018956. "
        "Apply at [Apply Directly](https://www.linkedin.com/jobs/view/4498412603) "
        "or https://boards.greenhouse.io/acme/jobs/81234567 "
        "UID `jobspy:linkedin:li-4498412603`."
    )
    cleaned = scrub_pii(raw)
    assert "S1234567A" not in cleaned
    assert "9123 4567" not in cleaned
    assert "87654321" not in cleaned
    assert "018956" not in cleaned
    assert "https://www.linkedin.com/jobs/view/4498412603" in cleaned
    assert "https://boards.greenhouse.io/acme/jobs/81234567" in cleaned
    assert "jobspy:linkedin:li-4498412603" in cleaned

    job = JobPosting(
        job_uid="jobspy:linkedin:li-4498412603",
        source="jobspy",
        source_job_id="linkedin:li-4498412603",
        company="Google",
        title="Forward Deployed Engineer",
        location="Singapore",
        description="Build GenAI apps.",
        apply_url="https://www.linkedin.com/jobs/view/4498412603",
        dedup_key=make_dedup_key("Google", "Forward Deployed Engineer"),
    )
    evaluation = FakeEvaluator({"jobspy:linkedin:li-4498412603": 90}).evaluate(job, [])
    packet = FakePacketGenerator().generate(job, [], evaluation)
    body = render_issue_body(job, evaluation, packet, rag_similarity=0.625)
    assert "[Apply Directly](https://www.linkedin.com/jobs/view/4498412603)" in body
    assert "`jobspy:linkedin:li-4498412603`" in body
    assert "9123 4567" not in body


def test_pipeline_caps_issues_scrubs_pii_and_records_all_evaluated(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    jobs = [
        JobPosting(
            job_uid="ats:1",
            source="ats",
            source_job_id="1",
            company="Alpha AI",
            title="AI Application Engineer",
            location="Singapore",
            description="Python RAG Pinecone LLM FastAPI. Singapore Citizen / PR only.",
            apply_url="https://alpha.ai/1",
            posted_at=now - timedelta(hours=6),
            dedup_key=make_dedup_key("Alpha AI", "AI Application Engineer"),
        ),
        JobPosting(
            job_uid="ats:2",
            source="ats",
            source_job_id="2",
            company="Beta Tech",
            title="Software Engineer (AI)",
            location="Singapore",
            description="Python FastAPI LLM Gemini systems.",
            apply_url="https://beta.tech/2",
            posted_at=now - timedelta(hours=6),
            dedup_key=make_dedup_key("Beta Tech", "Software Engineer (AI)"),
        ),
        JobPosting(
            job_uid="ats:3",
            source="ats",
            source_job_id="3",
            company="Gamma Labs",
            title="Backend Engineer",
            location="Singapore",
            description="Python FastAPI backend.",
            apply_url="https://gamma.labs/3",
            posted_at=now - timedelta(hours=6),
            dedup_key=make_dedup_key("Gamma Labs", "Backend Engineer"),
        ),
    ]

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()
    _seed_store(store, embedder)
    publisher = FakePublisher()
    summary_file = tmp_path / "summary.md"

    settings = AppSettings(
        vector_backend="local",
        local_state_db=tmp_path / "state.db",
        dry_run_dir=tmp_path / "dry_run",
        preferences_path=tmp_path / "no_prefs.yaml",
        github_step_summary=str(summary_file),
    )

    stats1 = run_job_hunter(
        settings,
        dry_run=False,
        max_issues=1,
        min_score=70,
        store=store,
        embedder=embedder,
        evaluator=FakeEvaluator({"ats:1": 91, "ats:2": 78, "ats:3": 55}),
        packet_generator=FakePacketGenerator(),
        sources=[FakeSource(jobs)],
        publisher=publisher,
    )

    assert stats1.llm_evaluated == 3
    assert stats1.shortlisted == 2
    assert stats1.published == 1
    assert len(publisher.published) == 1
    uid, labels, body = publisher.published[0]
    assert uid == "ats:1"
    assert "match:high" in labels
    assert "flag:sc-pr-only" in labels
    assert "9123 4567" not in body
    assert "123456" not in body
    assert summary_file.exists()

    # Second run skips published ats:1 and rejected ats:3, and publishes overflow ats:2.
    stats2 = run_job_hunter(
        settings,
        dry_run=False,
        max_issues=5,
        min_score=70,
        store=store,
        embedder=embedder,
        evaluator=FakeEvaluator({"ats:1": 91, "ats:2": 78, "ats:3": 55}),
        packet_generator=FakePacketGenerator(),
        sources=[FakeSource(jobs)],
        publisher=publisher,
    )
    assert stats2.skipped_seen == 2
    assert stats2.llm_evaluated == 1
    assert stats2.published == 1
    assert [u for u, _, _ in publisher.published] == ["ats:1", "ats:2"]

    # Third run skips ALL 3 jobs (2 published + 1 rejected).
    stats3 = run_job_hunter(
        settings,
        dry_run=False,
        max_issues=5,
        min_score=70,
        store=store,
        embedder=embedder,
        evaluator=FakeEvaluator({"ats:1": 91, "ats:2": 78, "ats:3": 55}),
        packet_generator=FakePacketGenerator(),
        sources=[FakeSource(jobs)],
        publisher=publisher,
    )
    assert stats3.skipped_seen == 3
    assert stats3.llm_evaluated == 0
    assert stats3.published == 0
    store.close()


def test_pipeline_dry_run_writes_local_markdown_without_marking_seen(tmp_path: Path) -> None:
    job = JobPosting(
        job_uid="ats:dry",
        source="ats",
        source_job_id="dry",
        company="DryRun Corp",
        title="AI Engineer",
        location="Singapore",
        description="Python RAG Pinecone FastAPI LLM Gemini.",
        apply_url="https://dryrun.sg/apply",
        posted_at=datetime.now(UTC) - timedelta(hours=2),
        dedup_key=make_dedup_key("DryRun Corp", "AI Engineer"),
    )
    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()
    _seed_store(store, embedder)
    settings = AppSettings(
        vector_backend="local",
        local_state_db=tmp_path / "state.db",
        dry_run_dir=tmp_path / "dry_run",
    )

    stats = run_job_hunter(
        settings,
        dry_run=True,
        max_issues=3,
        min_score=70,
        store=store,
        embedder=embedder,
        evaluator=FakeEvaluator({"ats:dry": 86}),
        packet_generator=FakePacketGenerator(),
        sources=[FakeSource([job])],
    )
    assert stats.published == 1
    md_files = list((tmp_path / "dry_run").glob("*.md"))
    assert len(md_files) == 1
    assert "DryRun Corp" in md_files[0].read_text(encoding="utf-8")
    # Dry-run must NOT persist into seen_jobs.
    assert store.filter_seen_jobs([job]) == set()
    store.close()


def test_gemini_model_defaults_and_retry_filter() -> None:
    settings = AppSettings()
    assert settings.gemini_eval_model == "gemini-3.5-flash-lite"
    assert settings.gemini_writer_model == "gemini-3.5-flash-lite"
    assert settings.gemini_fallback_model == "gemini-3.6-flash"

    class FakeAPIError(Exception):
        def __init__(self, code: int, message: str) -> None:
            super().__init__(message)
            self.code = code

    assert is_retryable_gemini_error(FakeAPIError(404, "404 NOT_FOUND")) is False
    assert is_retryable_gemini_error(FakeAPIError(400, "400 INVALID_ARGUMENT")) is False
    assert is_retryable_gemini_error(FakeAPIError(429, "429 RESOURCE_EXHAUSTED")) is True
    assert is_retryable_gemini_error(FakeAPIError(503, "503 UNAVAILABLE")) is True
    assert is_retryable_gemini_error(RuntimeError("404 NOT_FOUND model missing")) is False
    assert is_retryable_gemini_error(RuntimeError("temporary network timeout")) is True

    assert is_transient_overload_error(FakeAPIError(503, "503 UNAVAILABLE")) is True
    assert is_transient_overload_error(FakeAPIError(429, "429 RESOURCE_EXHAUSTED")) is True
    assert is_transient_overload_error(FakeAPIError(404, "404 NOT_FOUND")) is False

    assert parse_retry_delay_seconds(RuntimeError("Please retry in 36.79585672s.")) == 36.79585672
    assert (
        abs(
            (parse_retry_delay_seconds(RuntimeError("Please retry in 997.468682ms.")) or 0)
            - 0.997468682
        )
        < 1e-6
    )
    assert parse_retry_delay_seconds(RuntimeError("{'retryDelay': '36s'}")) == 36.0
    assert parse_retry_delay_seconds(RuntimeError("Please retry in 999s.")) == 65.0
    assert parse_retry_delay_seconds(RuntimeError("503 UNAVAILABLE")) is None


def test_gemini_evaluator_falls_back_on_503(monkeypatch) -> None:
    calls: list[str] = []

    class FakeResponse:
        text = MatchEvaluation(
            overall_score=84,
            subscores=MatchSubscores(
                skills_match=85,
                experience_match=80,
                ai_domain_fit=88,
                project_relevance=83,
            ),
            verdict="good_match",
            matched_skills=["Python", "RAG"],
            rationale="Fallback evaluation succeeded.",
        ).model_dump_json()

    class FakeModels:
        def generate_content(self, *, model: str, contents: str, config: object) -> FakeResponse:
            del contents, config
            calls.append(model)
            if model == "gemini-3.5-flash-lite":
                raise RuntimeError("503 UNAVAILABLE: high demand")
            return FakeResponse()

    class FakeClient:
        models = FakeModels()

    evaluator = GeminiMatchEvaluator(
        api_key="fake-key",
        model="gemini-3.5-flash-lite",
        fallback_model="gemini-3.6-flash",
        min_interval_seconds=0.0,
    )
    evaluator.client = FakeClient()  # type: ignore[assignment]
    # Bypass tenacity retry loop sleeps in unit test.
    monkeypatch.setattr(evaluator, "_generate_with_retries", evaluator._call_once)

    job = JobPosting(
        job_uid="ats:fb",
        source="ats",
        source_job_id="fb",
        company="Fallback Corp",
        title="AI Engineer",
        location="Singapore",
        description="Build RAG applications.",
        apply_url="https://fallback.example/apply",
        dedup_key=make_dedup_key("Fallback Corp", "AI Engineer"),
    )
    result = evaluator.evaluate(job, [])
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.6-flash"]
    assert result.overall_score == 84
    assert result.rationale == "Fallback evaluation succeeded."


def test_vectordb_sync_clears_non_published_seen_only_on_change(tmp_path: Path) -> None:
    resume_dir = tmp_path / "resume"
    resume_dir.mkdir()
    resume_file = resume_dir / "resume.md"
    resume_file.write_text("# Summary\nPython FastAPI developer.", encoding="utf-8")

    store = SQLiteVectorStore(tmp_path / "state.db")
    store.ensure_ready()
    embedder = FakeEmbedder()
    settings = AppSettings(
        vector_backend="local",
        local_state_db=tmp_path / "state.db",
        resume_dir=resume_dir,
        github_username="",
        github_repository="",
    )

    pub = JobPosting(
        job_uid="ats:pub",
        source="ats",
        source_job_id="pub",
        company="Pub Corp",
        title="AI Engineer",
        location="Singapore",
        description="Build RAG apps.",
        apply_url="https://pub.example/1",
        dedup_key=make_dedup_key("Pub Corp", "AI Engineer"),
    )
    rejected = JobPosting(
        job_uid="ats:rej",
        source="ats",
        source_job_id="rej",
        company="Rej Corp",
        title="Software Engineer",
        location="Singapore",
        description="Build Python APIs.",
        apply_url="https://rej.example/2",
        dedup_key=make_dedup_key("Rej Corp", "Software Engineer"),
    )

    # First sync indexes resume -> clears non-published seen_jobs while preserving published:#1.
    store.mark_jobs_seen(
        [pub, rejected], {pub.job_uid: "published:#1", rejected.job_uid: "score:62"}
    )
    run_vector_db_action(settings, "sync", store=store, embedder=embedder)
    assert store.filter_seen_jobs([pub, rejected]) == {pub.job_uid}

    # No-op sync (unchanged resume) must NOT clear newly rejected jobs.
    store.mark_jobs_seen([rejected], {rejected.job_uid: "score:64"})
    run_vector_db_action(settings, "sync", store=store, embedder=embedder)
    assert store.filter_seen_jobs([pub, rejected]) == {pub.job_uid, rejected.job_uid}

    # Updating the resume clears non-published again while keeping published:#1.
    resume_file.write_text(
        "# Summary\nPython FastAPI RAG Pinecone Gemini engineer.", encoding="utf-8"
    )
    run_vector_db_action(settings, "sync", store=store, embedder=embedder)
    assert store.filter_seen_jobs([pub, rejected]) == {pub.job_uid}
    store.close()


def test_pipeline_excludes_llm_detected_no_sponsorship_when_required(tmp_path: Path) -> None:
    job = JobPosting(
        job_uid="ats:hidden-no-spon",
        source="ats",
        source_job_id="hidden-no-spon",
        company="Subtle Corp",
        title="AI Engineer",
        location="Singapore",
        description="Python RAG Pinecone FastAPI LLM Gemini.",
        apply_url="https://subtle.example/apply",
        posted_at=datetime.now(UTC) - timedelta(hours=2),
        dedup_key=make_dedup_key("Subtle Corp", "AI Engineer"),
    )

    class NoSponsorshipEvaluator(FakeEvaluator):
        def evaluate(self, j: JobPosting, evidence_chunks: list[RetrievedChunk]) -> MatchEvaluation:
            ev = super().evaluate(j, evidence_chunks)
            return ev.model_copy(update={"work_auth_flag": "no_sponsorship"})

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()
    _seed_store(store, embedder)
    publisher = FakePublisher()

    # Uses real profile/preferences.yaml (require_sponsorship: true, min_monthly_salary_sgd: 8000).
    settings = AppSettings(
        vector_backend="local",
        local_state_db=tmp_path / "state.db",
        dry_run_dir=tmp_path / "dry_run",
    )
    prefs = settings.load_preferences()
    assert prefs.filters.min_monthly_salary_sgd == 8000
    assert prefs.filters.require_sponsorship is True

    stats = run_job_hunter(
        settings,
        dry_run=False,
        max_issues=5,
        min_score=70,
        store=store,
        embedder=embedder,
        evaluator=NoSponsorshipEvaluator({"ats:hidden-no-spon": 95}),
        packet_generator=FakePacketGenerator(),
        sources=[FakeSource([job])],
        publisher=publisher,
    )
    assert stats.shortlisted == 0
    assert stats.published == 0
    assert stats.filter_reasons.get("llm_work_auth_no_sponsorship") == 1
    assert publisher.published == []
    assert store.filter_seen_jobs([job]) == {job.job_uid}
    store.close()
