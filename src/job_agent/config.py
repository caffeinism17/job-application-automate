from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CandidateConfig(BaseModel):
    name: str = "Candidate"
    location: str = "Singapore"
    target_roles: list[str] = Field(
        default_factory=lambda: [
            "Software Engineer",
            "AI Application Engineer",
        ]
    )


class FiltersConfig(BaseModel):
    location_keywords: list[str] = Field(
        default_factory=lambda: ["singapore", ", sg", "(sg)", "sg -"]
    )
    include_title_keywords: list[str] = Field(
        default_factory=lambda: [
            "software engineer",
            "ai engineer",
            "ai application engineer",
            "llm",
            "backend",
            "full stack",
        ]
    )
    exclude_title_keywords: list[str] = Field(
        default_factory=lambda: ["intern", "internship", "director", "vp ", "recruiter"]
    )
    exclude_companies: list[str] = Field(default_factory=list)
    min_monthly_salary_sgd: int | None = None
    require_sponsorship: bool = False
    posted_within_days: int = 7


class ScoringConfig(BaseModel):
    min_rag_similarity: float = 0.35
    min_llm_score: int = 70
    high_match_score: int = 85
    max_issues_per_run: int = 10
    max_llm_evals_per_run: int = 40
    top_k_resume: int = 8
    top_k_github: int = 6
    pinecone_fetch_k: int = 20


class GitHubShowcaseConfig(BaseModel):
    username: str = ""
    include_repos: list[str] = Field(default_factory=list)
    exclude_repos: list[str] = Field(default_factory=list)
    include_forks: bool = False
    include_archived: bool = False
    max_repos: int = 30
    generate_repo_summaries: bool = False


class PreferencesConfig(BaseModel):
    candidate: CandidateConfig = Field(default_factory=CandidateConfig)
    filters: FiltersConfig = Field(default_factory=FiltersConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    github_showcase: GitHubShowcaseConfig = Field(default_factory=GitHubShowcaseConfig)


class MCFSourceConfig(BaseModel):
    enabled: bool = False
    queries: list[str] = Field(default_factory=lambda: ["software engineer", "ai engineer"])
    max_pages_per_query: int = 2
    limit_per_page: int = 100


class ATSSourceConfig(BaseModel):
    enabled: bool = True
    greenhouse: list[str] = Field(default_factory=list)
    lever: list[str] = Field(default_factory=list)
    ashby: list[str] = Field(default_factory=list)


class JobSpySourceConfig(BaseModel):
    enabled: bool = True
    sites: list[str] = Field(default_factory=lambda: ["indeed", "linkedin"])
    search_terms: list[str] = Field(
        default_factory=lambda: ["AI Application Engineer", "Software Engineer"]
    )
    hours_old: int = 48
    results_wanted: int = 20


class AdzunaSourceConfig(BaseModel):
    enabled: bool = True
    country: str = "sg"
    queries: list[str] = Field(
        default_factory=lambda: [
            "software engineer",
            "ai engineer",
            "ai application engineer",
            "llm engineer",
        ]
    )
    max_pages_per_query: int = 1
    results_per_page: int = 50
    max_days_old: int = 7


class JSearchSourceConfig(BaseModel):
    enabled: bool = True
    country: str = "sg"
    queries: list[str] = Field(
        default_factory=lambda: [
            "AI Application Engineer in Singapore",
            "AI Engineer in Singapore",
            "Software Engineer AI in Singapore",
        ]
    )
    date_posted: str = "week"
    num_pages: int = 1
    employment_types: str = "FULLTIME"


class SourcesConfig(BaseModel):
    mycareersfuture: MCFSourceConfig = Field(default_factory=MCFSourceConfig)
    ats: ATSSourceConfig = Field(default_factory=ATSSourceConfig)
    adzuna: AdzunaSourceConfig = Field(default_factory=AdzunaSourceConfig)
    jsearch: JSearchSourceConfig = Field(default_factory=JSearchSourceConfig)
    jobspy: JobSpySourceConfig = Field(default_factory=JobSpySourceConfig)


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # AI & Embeddings
    gemini_api_key: str = ""
    gemini_eval_model: str = "gemini-3.5-flash-lite"
    gemini_writer_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.6-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768

    # Vector Store
    vector_backend: Literal["pinecone", "local"] = "pinecone"
    pinecone_api_key: str = ""
    pinecone_index_name: str = "job-agent"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    local_state_db: Path = Path(".state/state.db")

    # Google Drive Personal Docs Ingestion (Folder)
    gdrive_service_account_json: str = ""
    gdrive_folder_id: str = ""

    # GitHub
    github_token: str = ""
    github_username: str = ""
    github_repository: str = ""
    target_issues_repo: str = ""
    target_issues_token: str = ""

    # Optional Job Aggregator APIs (auto-skipped when unset)
    adzuna_app_id: str = ""
    adzuna_app_key: str = ""
    rapidapi_key: str = ""

    # Paths
    preferences_path: Path = Path("profile/preferences.yaml")
    sources_path: Path = Path("profile/sources.yaml")
    resume_dir: Path = Path("profile/resume")
    dry_run_dir: Path = Path(".state/dry_run")

    # Runtime
    github_step_summary: str = ""

    def load_preferences(self) -> PreferencesConfig:
        if not self.preferences_path.exists():
            return PreferencesConfig()
        raw = yaml.safe_load(self.preferences_path.read_text(encoding="utf-8")) or {}
        return PreferencesConfig.model_validate(raw)

    def load_sources(self) -> SourcesConfig:
        if not self.sources_path.exists():
            return SourcesConfig()
        raw = yaml.safe_load(self.sources_path.read_text(encoding="utf-8")) or {}
        return SourcesConfig.model_validate(raw)

    def resolve_github_username(self, prefs: PreferencesConfig | None = None) -> str:
        if self.github_username.strip():
            return self.github_username.strip()
        if prefs and prefs.github_showcase.username.strip():
            return prefs.github_showcase.username.strip()
        if "/" in self.github_repository:
            return self.github_repository.split("/", 1)[0].strip()
        return ""

    def resolve_issues_repo(self) -> str:
        if self.target_issues_repo.strip():
            return self.target_issues_repo.strip()
        return self.github_repository.strip()

    def resolve_issues_token(self) -> str:
        if self.target_issues_token.strip():
            return self.target_issues_token.strip()
        return self.github_token.strip()

    def has_gdrive_config(self) -> bool:
        return bool(self.gdrive_service_account_json.strip() and self.gdrive_folder_id.strip())
