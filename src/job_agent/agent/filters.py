from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from job_agent.config import PreferencesConfig
from job_agent.models import JobPosting, WorkAuthFlag
from job_agent.sources.base import is_singapore_location

_SC_PR_RE = re.compile(
    r"\b(singapore\s+citizen(s)?(\s+only)?|singaporean(s)?\s+only|sc\s*/\s*pr(\s+only)?|"
    r"sc\s+or\s+pr|pr\s+only|citizens?\s+and\s+permanent\s+residents?\s+only|"
    r"permanent\s+resident(s)?\s+only|singapore\s+resident(s)?\s+only|local(s)?\s+only|"
    r"security\s+clearance|g50|cat\s*1\s+clearance|ministry\s+of\s+defence|mindef)\b",
    re.IGNORECASE,
)

_NO_SPONSORSHIP_RE = re.compile(
    r"\b(no\s+(visa\s+|work\s+pass\s+|ep\s+)?sponsorship|"
    r"unable\s+to\s+sponsor|cannot\s+sponsor|will\s+not\s+sponsor|"
    r"do\s+not\s+(?:offer\s+|provide\s+)?(?:visa\s+|work\s+pass\s+|ep\s+)?sponsorship|"
    r"don't\s+(?:offer\s+|provide\s+)?(?:visa\s+|work\s+pass\s+|ep\s+)?sponsor(?:ship)?|"
    r"does\s+not\s+(?:offer|provide)\s+(?:visa\s+|work\s+pass\s+|ep\s+)?sponsorship|"
    r"not\s+(?:able\s+to\s+|eligible\s+for\s+)sponsor(?:ship)?|"
    r"without\s+(?:requiring\s+)?(?:visa\s+|work\s+pass\s+|ep\s+)?sponsorship|"
    r"must\s+(?:already\s+)?(?:have|hold|possess)\s+(?:valid\s+)?(?:singapore\s+)?work\s+(?:authorization|authorisation|rights)|"
    r"not\s+eligible\s+for\s+(?:ep|work\s+pass|s\s+pass))\b",
    re.IGNORECASE,
)

# Require an explicit SGD / S$ / SG$ currency prefix to avoid matching unrelated numbers.
_SGD_SALARY_RE = re.compile(
    r"(?:SGD|SG\$|S\$)\s*([\d,]+(?:\.\d+)?)\s*(k)?"
    r"(?:\s*(?:-|–|—|to)\s*(?:(?:SGD|SG\$|S\$)\s*)?([\d,]+(?:\.\d+)?)\s*(k)?)?"
    r"(?:\s*(?:/|per)\s*(year|yr|annum|annual|month|mo|hour|hr|day)|(\s*p\.?a\.?))?",
    re.IGNORECASE,
)

_SOURCE_PRIORITY = {"ats": 0, "jsearch": 1, "mcf": 2, "adzuna": 3, "jobspy": 4}


def _parse_amount(num_str: str, k_suffix: str | None) -> float:
    value = float(num_str.replace(",", ""))
    if k_suffix:
        value *= 1000.0
    return value


def extract_monthly_salary_range_sgd(text: str) -> tuple[int | None, int | None]:
    """Extract an explicit SGD monthly salary (min, max) from salary_text or description."""
    if not text:
        return None, None
    for match in _SGD_SALARY_RE.finditer(text):
        period = (match.group(5) or match.group(6) or "").strip().lower()
        if period in {"hour", "hr", "day"}:
            continue
        raw_min = _parse_amount(match.group(1), match.group(2))
        raw_max = _parse_amount(match.group(3), match.group(4)) if match.group(3) else None
        # Ignore tiny non-salary amounts (e.g., "SGD 50 voucher").
        if raw_min < 1000 and (raw_max is None or raw_max < 1000):
            continue
        is_annual = period in {"year", "yr", "annum", "annual"} or "p.a" in period or period == "pa"
        if not period and (raw_min >= 25_000 or (raw_max is not None and raw_max >= 25_000)):
            is_annual = True
        sal_min = int(raw_min / 12) if is_annual else int(raw_min)
        sal_max = (
            (int(raw_max / 12) if is_annual else int(raw_max)) if raw_max is not None else None
        )
        if sal_max is not None and sal_max < sal_min:
            sal_min, sal_max = sal_max, sal_min
        return sal_min, sal_max
    return None, None


def detect_work_auth_flag(text: str) -> WorkAuthFlag:
    if not text:
        return "none"
    if _SC_PR_RE.search(text):
        return "sc_pr_only"
    if _NO_SPONSORSHIP_RE.search(text):
        return "no_sponsorship"
    return "none"


def deduplicate_jobs(jobs: list[JobPosting]) -> list[JobPosting]:
    """Deduplicate within the current batch, preferring richer ATS > JSearch > MCF > Adzuna > JobSpy."""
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

        sal_min, sal_max = job.salary_min_sgd, job.salary_max_sgd
        if sal_min is None and sal_max is None and cfg.min_monthly_salary_sgd is not None:
            sal_min, sal_max = extract_monthly_salary_range_sgd(job.salary_text or "")
            if sal_min is None and sal_max is None:
                sal_min, sal_max = extract_monthly_salary_range_sgd(job.description)

        effective_ceiling = sal_max if sal_max is not None else sal_min
        if (
            cfg.min_monthly_salary_sgd is not None
            and effective_ceiling is not None
            and effective_ceiling < cfg.min_monthly_salary_sgd
        ):
            dropped.append((job, "below_salary"))
            continue

        flag = detect_work_auth_flag(f"{job.title}\n{job.description}")
        updated = job.model_copy(
            update={
                "work_auth_flag": flag,
                "salary_min_sgd": sal_min,
                "salary_max_sgd": sal_max,
            }
        )

        if cfg.require_sponsorship and flag in {"sc_pr_only", "no_sponsorship"}:
            dropped.append((updated, f"work_auth_{flag}"))
            continue

        kept.append(updated)

    return kept, dropped
