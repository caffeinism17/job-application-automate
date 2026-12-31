from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["resume", "github_repo"]
WorkAuthFlag = Literal["none", "sc_pr_only", "no_sponsorship", "unclear"]


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_type: SourceType
    source_name: str
    chunk_index: int
    section_title: str = "General"
    content: str
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    source_type: SourceType
    source_name: str
    section_title: str
    content: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def citation_tag(self) -> str:
        prefix = "RESUME" if self.source_type == "resume" else "REPO"
        if self.section_title:
            return f"[{prefix}:{self.source_name} | {self.section_title}]"
        return f"[{prefix}:{self.source_name}]"


class JobPosting(BaseModel):
    job_uid: str
    source: Literal["mcf", "ats", "jobspy", "adzuna", "jsearch"]
    source_job_id: str
    company: str
    title: str
    location: str
    description: str
    apply_url: str
    salary_text: str | None = None
    salary_min_sgd: int | None = None
    salary_max_sgd: int | None = None
    employment_type: str | None = None
    posted_at: datetime | None = None
    skills: list[str] = Field(default_factory=list)
    work_auth_flag: WorkAuthFlag = "none"
    dedup_key: str


class MatchSubscores(BaseModel):
    skills_match: int = Field(ge=0, le=100)
    experience_match: int = Field(ge=0, le=100)
    ai_domain_fit: int = Field(ge=0, le=100)
    project_relevance: int = Field(ge=0, le=100)


class RepoMatch(BaseModel):
    repo_name: str
    repo_url: str = ""
    relevance_reason: str
    talking_point: str


class MatchEvaluation(BaseModel):
    overall_score: int = Field(ge=0, le=100)
    subscores: MatchSubscores
    verdict: Literal["strong_match", "good_match", "weak_match", "mismatch"]
    work_auth_flag: WorkAuthFlag = "none"
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills_or_gaps: list[str] = Field(default_factory=list)
    recommended_repos: list[RepoMatch] = Field(default_factory=list)
    rationale: str


class ResumeBulletSuggestion(BaseModel):
    section: str
    suggestion: str
    grounded_in: str


class ScreeningQA(BaseModel):
    question: str
    answer: str
    grounded_in: str


class ApplicationPacket(BaseModel):
    cover_letter: str
    tailored_summary: str
    resume_suggestions: list[ResumeBulletSuggestion] = Field(default_factory=list)
    repo_showcase: list[RepoMatch] = Field(default_factory=list)
    screening_qa: list[ScreeningQA] = Field(default_factory=list)
    grounding_sources: list[str] = Field(default_factory=list)
    honest_gaps: list[str] = Field(default_factory=list)


class IndexStats(BaseModel):
    backend: str
    namespaces: dict[str, int] = Field(default_factory=dict)
    total_vectors: int = 0


class IngestResult(BaseModel):
    namespace: str
    scanned: int = 0
    indexed: int = 0
    skipped_unchanged: int = 0
    deleted: int = 0
    chunks_upserted: int = 0
    errors: list[str] = Field(default_factory=list)


class PublishedMatch(BaseModel):
    job: JobPosting
    rag_similarity: float
    evaluation: MatchEvaluation
    packet: ApplicationPacket
    issue_url: str | None = None
    issue_number: int | None = None
    dry_run_path: str | None = None


class RunStats(BaseModel):
    fetched_total: int = 0
    fetched_by_source: dict[str, int] = Field(default_factory=dict)
    skipped_seen: int = 0
    filtered_out: int = 0
    filter_reasons: dict[str, int] = Field(default_factory=dict)
    rag_candidates: int = 0
    rag_below_threshold: int = 0
    llm_evaluated: int = 0
    shortlisted: int = 0
    published: int = 0
    errors: list[str] = Field(default_factory=list)
    matches: list[PublishedMatch] = Field(default_factory=list)
