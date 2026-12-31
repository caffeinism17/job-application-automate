from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from job_agent.config import AdzunaSourceConfig
from job_agent.models import JobPosting
from job_agent.sources.base import html_to_text, make_dedup_key

logger = logging.getLogger(__name__)

_ADZUNA_API_BASE = "https://api.adzuna.com/v1/api/jobs"


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _format_salary(item: dict[str, Any], country: str) -> tuple[str | None, int | None, int | None]:
    s_min = item.get("salary_min")
    s_max = item.get("salary_max")
    if not isinstance(s_min, (int, float)) and not isinstance(s_max, (int, float)):
        return None, None, None
    currency = "SGD" if country.lower() == "sg" else ""
    prefix = f"{currency} " if currency else ""
    min_int = int(s_min) if isinstance(s_min, (int, float)) else None
    max_int = int(s_max) if isinstance(s_max, (int, float)) else None
    if min_int is not None and max_int is not None:
        text = f"{prefix}{min_int:,} - {max_int:,}"
    elif min_int is not None:
        text = f"{prefix}{min_int:,}+"
    else:
        text = f"Up to {prefix}{max_int:,}"
    if item.get("salary_is_predicted"):
        text = f"{text} (est.)"
    monthly_min = int(min_int / 12) if (currency == "SGD" and min_int is not None) else None
    monthly_max = int(max_int / 12) if (currency == "SGD" and max_int is not None) else None
    return text, monthly_min, monthly_max


class AdzunaSource:
    """Official Adzuna Jobs API v1 source (supports Singapore 'sg' and other countries)."""

    name = "adzuna"

    def __init__(
        self,
        config: AdzunaSourceConfig,
        *,
        app_id: str = "",
        app_key: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.app_id = app_id.strip()
        self.app_key = app_key.strip()
        self._external_client = client

    def fetch(self) -> list[JobPosting]:
        if not self.config.enabled:
            return []
        if not self.app_id or not self.app_key:
            logger.info("Adzuna credentials not configured; skipping Adzuna source.")
            return []

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=20.0,
            headers={"User-Agent": "job-agent/0.1.0", "Accept": "application/json"},
        )
        country = self.config.country.lower().strip() or "sg"
        default_loc = "Singapore" if country == "sg" else country.upper()
        seen_ids: set[str] = set()
        postings: list[JobPosting] = []

        try:
            for query in self.config.queries:
                for page in range(1, self.config.max_pages_per_query + 1):
                    url = f"{_ADZUNA_API_BASE}/{country}/search/{page}"
                    params = {
                        "app_id": self.app_id,
                        "app_key": self.app_key,
                        "what": query,
                        "results_per_page": self.config.results_per_page,
                        "max_days_old": self.config.max_days_old,
                        "content-type": "application/json",
                    }
                    try:
                        resp = client.get(url, params=params)
                        resp.raise_for_status()
                        data = resp.json()
                    except Exception as exc:
                        logger.warning("Adzuna query '%s' page %d failed: %s", query, page, exc)
                        break

                    results = data.get("results") or []
                    if not results:
                        break

                    for item in results:
                        if not isinstance(item, dict):
                            continue
                        job_id = str(item.get("id") or "").strip()
                        title = html_to_text(str(item.get("title") or "")).strip()
                        if not job_id or not title or job_id in seen_ids:
                            continue
                        seen_ids.add(job_id)

                        company = (
                            str((item.get("company") or {}).get("display_name") or "").strip()
                            or "Unknown Company"
                        )
                        location = (
                            str((item.get("location") or {}).get("display_name") or "").strip()
                            or default_loc
                        )
                        description = html_to_text(str(item.get("description") or ""))
                        salary_text, salary_min, salary_max = _format_salary(item, country)
                        contract_type = str(item.get("contract_type") or "").strip() or None

                        postings.append(
                            JobPosting(
                                job_uid=f"adzuna:{country}:{job_id}",
                                source="adzuna",
                                source_job_id=f"{country}:{job_id}",
                                company=company,
                                title=title,
                                location=location,
                                description=description,
                                apply_url=str(item.get("redirect_url") or ""),
                                salary_text=salary_text,
                                salary_min_sgd=salary_min,
                                salary_max_sgd=salary_max,
                                employment_type=contract_type,
                                posted_at=_parse_iso(item.get("created")),
                                dedup_key=make_dedup_key(company, title),
                            )
                        )
            return postings
        finally:
            if own_client:
                client.close()
