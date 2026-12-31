from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from typing import Any

from job_agent.config import JobSpySourceConfig
from job_agent.models import JobPosting
from job_agent.sources.base import make_dedup_key

logger = logging.getLogger(__name__)


def _clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    return str(val).strip()


def _parse_date(val: Any) -> datetime | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=UTC)
    text = _clean_str(val)
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


class JobSpySource:
    """Best-effort LinkedIn/Indeed SG scraper using optional python-jobspy package."""

    name = "jobspy"

    def __init__(self, config: JobSpySourceConfig, enabled_override: bool = True) -> None:
        self.config = config
        self.enabled_override = enabled_override

    def fetch(self) -> list[JobPosting]:
        if not self.config.enabled or not self.enabled_override:
            return []

        try:
            from jobspy import scrape_jobs  # type: ignore[import-not-found]
        except ImportError:
            logger.warning(
                "python-jobspy is not installed; skipping JobSpy source. "
                "Install with `uv sync --extra jobspy` to enable best-effort LinkedIn/Indeed scraping."
            )
            return []

        postings: list[JobPosting] = []
        seen_ids: set[str] = set()

        for site in self.config.sites:
            for term in self.config.search_terms:
                try:
                    df = scrape_jobs(
                        site_name=[site],
                        search_term=term,
                        location="Singapore",
                        country_indeed="Singapore",
                        results_wanted=self.config.results_wanted,
                        hours_old=self.config.hours_old,
                        linkedin_fetch_description=True,
                    )
                except Exception as exc:
                    logger.warning(
                        "JobSpy scrape failed for site='%s' term='%s': %s", site, term, exc
                    )
                    continue

                if df is None or getattr(df, "empty", True):
                    continue

                for row in df.to_dict(orient="records"):
                    job_url = _clean_str(row.get("job_url"))
                    raw_id = _clean_str(row.get("id")) or job_url
                    title = _clean_str(row.get("title"))
                    company = _clean_str(row.get("company")) or "Unknown Company"
                    if not raw_id or not title or raw_id in seen_ids:
                        continue
                    seen_ids.add(raw_id)

                    min_amt = row.get("min_amount")
                    max_amt = row.get("max_amount")
                    currency = _clean_str(row.get("currency")) or "SGD"
                    interval = _clean_str(row.get("interval")).lower()
                    salary_text: str | None = None
                    salary_min_sgd: int | None = None
                    salary_max_sgd: int | None = None
                    has_min = isinstance(min_amt, (int, float)) and not math.isnan(min_amt)
                    has_max = isinstance(max_amt, (int, float)) and not math.isnan(max_amt)
                    if has_min:
                        if has_max:
                            salary_text = f"{currency} {int(min_amt):,} - {int(max_amt):,}"
                        else:
                            salary_text = f"{currency} {int(min_amt):,}+"
                    elif has_max:
                        salary_text = f"Up to {currency} {int(max_amt):,}"
                    if interval and salary_text:
                        salary_text = f"{salary_text} / {interval}"

                    if currency.upper() == "SGD" and interval not in {
                        "hourly",
                        "hour",
                        "daily",
                        "day",
                    }:
                        is_annual = interval in {"yearly", "annual", "year"}
                        if has_min:
                            min_f = float(min_amt)
                            salary_min_sgd = (
                                int(min_f / 12)
                                if (is_annual or (not interval and min_f >= 25_000))
                                else int(min_f)
                            )
                        if has_max:
                            max_f = float(max_amt)
                            salary_max_sgd = (
                                int(max_f / 12)
                                if (is_annual or (not interval and max_f >= 25_000))
                                else int(max_f)
                            )

                    postings.append(
                        JobPosting(
                            job_uid=f"jobspy:{site}:{raw_id}",
                            source="jobspy",
                            source_job_id=f"{site}:{raw_id}",
                            company=company,
                            title=title,
                            location=_clean_str(row.get("location")) or "Singapore",
                            description=_clean_str(row.get("description")),
                            apply_url=job_url,
                            salary_text=salary_text,
                            salary_min_sgd=salary_min_sgd,
                            salary_max_sgd=salary_max_sgd,
                            employment_type=_clean_str(row.get("job_type")) or None,
                            posted_at=_parse_date(row.get("date_posted")),
                            dedup_key=make_dedup_key(company, title),
                        )
                    )
        return postings
