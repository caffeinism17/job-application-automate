from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from job_agent.config import PreferencesConfig
from job_agent.models import JobPosting, WorkAuthFlag
from job_agent.sources.base import is_singapore_location

_SC_PR_RE = re.compile(
    r"\b(singapore\s+citizen(s)?(\s+only)?|singaporean(s)?\s+only|sc\s*/\s*pr(\s+only)?|"
    r"sc\s+or\s+pr|pr\s+only|citizens?\s+and\s+permanent\s+residents?\s+only|"
    r"security\s+clearance|g50|cat\s*1\s+clearance|ministry\s+of\s+defence|mindef)\b",
    re.IGNORECASE,
)

_NO_SPONSORSHIP_RE = re.compile(
    r"\b(no\s+(visa\s+|work\s+pass\s+|ep\s+)?sponsorship|"
    r"unable\s+to\s+sponsor|cannot\s+sponsor|will\s+not\s+sponsor|"
    r"does\s+not\s+offer\s+sponsorship|without\s+sponsorship|"
    r"not\s+eligible\s+for\s+(ep|work\s+pass|s\s+pass))\b",
    re.IGNORECASE,
)

_SOURCE_PRIORITY = {"ats": 0, "jsearch": 1, "mcf": 2, "adzuna": 3, "jobspy": 4}


def detect_work_auth_flag(text: str) -> WorkAuthFlag:
    if not text:
        return "none"
    if _SC_PR_RE.search(text):
        return "sc_pr_only"
    if _NO_SPONSORSHIP_RE.search(text):
        return "no_sponsorship"
    return "none"


def deduplicate_jobs(jobs: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate within the current batch, preferring richer ATS > MCF > JobSpy URLs."""
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (_SOURCE_PRIORITY.get(j.source, 9), -len(j.description)),
    )
    seen_uids: set[str] = set()
    seen_dedup_keys: set[str] = set()
    unique: list[JobPosting] = []
    for job in sorted_jobs:
        if job.job_uid in seen_uids or job.dedup_key in seen_dedup_keys:
            continue
        seen_uids.add(job.job_uid)
        seen_dedup_keys.add(job.dedup_key)
        unique.append(job)
    return unique


def apply_hard_filters(
    jobs: list[JobPosting],
    prefs: PreferencesConfig,
    *,
    now: datetime | None = None,
) -> tuple[list[JobPosting], list[tuple[JobPosting, str]]]:
    """Apply deterministic $0-cost Singapore location, recency, title, salary, and work-auth filters."""
    cfg = prefs.filters
    current_time = now or datetime.now(UTC)
    cutoff = current_time - timedelta(days=cfg.posted_within_days)

    include_kws = [k.lower() for k in cfg.include_title_keywords]
    exclude_kws = [k.lower() for k in cfg.exclude_title_keywords]
    exclude_companies = [c.lower() for c in cfg.exclude_companies]

    kept: list[JobPosting] = []
    dropped: list[tuple[JobPosting, str]] = []

    for job in jobs:
        if not is_singapore_location(job.location, cfg.location_keywords):
            dropped.append((job, "non_singapore"))
            continue

        if job.posted_at is not None:
            posted_utc = (
                job.posted_at if job.posted_at.tzinfo else job.posted_at.replace(tzinfo=UTC)
            )
            if posted_utc < cutoff:
                dropped.append((job, "stale"))
                continue

        title_lower = job.title.lower()
        if any(ex in title_lower for ex in exclude_kws):
            dropped.append((job, "excluded_title"))
            continue

        if include_kws and not any(inc in title_lower for inc in include_kws):
            dropped.append((job, "irrelevant_title"))
            continue

        company_lower = job.company.lower()
        if any(ex_co in company_lower for ex_co in exclude_companies):
            dropped.append((job, "excluded_company"))
            continue

        if (
            cfg.min_monthly_salary_sgd is not None
            and job.salary_min_sgd is not None
            and job.salary_min_sgd < cfg.min_monthly_salary_sgd
        ):
            dropped.append((job, "below_salary"))
            continue

        flag = detect_work_auth_flag(f"{job.title}\n{job.description}")
        updated = job.model_copy(update={"work_auth_flag": flag})

        if cfg.require_sponsorship and flag in {"sc_pr_only", "no_sponsorship"}:
            dropped.append((updated, f"work_auth_{flag}"))
            continue

        kept.append(updated)

    return kept, dropped
