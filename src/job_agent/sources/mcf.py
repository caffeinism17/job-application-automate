from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from job_agent.config import MCFSourceConfig
from job_agent.models import JobPosting
from job_agent.sources.base import html_to_text, make_dedup_key

logger = logging.getLogger(__name__)

_MCF_API_BASE = "https://api.mycareersfuture.gov.sg/v2/jobs"


def _parse_datetime(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _format_salary(salary: dict[str, Any] | None) -> tuple[str | None, int | None, int | None]:
    if not isinstance(salary, dict):
        return None, None, None
    s_min = salary.get("minimum")
    s_max = salary.get("maximum")
    s_type = (salary.get("type") or {}).get("salaryType", "Monthly")
    if s_min is None and s_max is None:
        return None, None, None
    min_int = int(s_min) if isinstance(s_min, (int, float)) else None
    max_int = int(s_max) if isinstance(s_max, (int, float)) else None
    if min_int is not None and max_int is not None:
        text = f"SGD {min_int:,} - {max_int:,} / {s_type}"
    elif min_int is not None:
        text = f"SGD {min_int:,}+ / {s_type}"
    else:
        text = f"Up to SGD {max_int:,} / {s_type}"
    is_monthly = str(s_type).lower().startswith("month")
    monthly_min = min_int if is_monthly else None
    monthly_max = max_int if is_monthly else None
    return text, monthly_min, monthly_max


class MyCareersFutureSource:
    """Public JSON API client for Singapore's MyCareersFuture portal."""

    name = "mcf"

    def __init__(
        self,
        config: MCFSourceConfig,
        *,
        client: httpx.Client | None = None,
        delay_seconds: float = 0.35,
    ) -> None:
        self.config = config
        self._external_client = client
        self.delay_seconds = delay_seconds

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception_type(httpx.TransportError),
        reraise=True,
    )
    def _get_json(
        self, client: httpx.Client, url: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        resp = client.get(
            url,
            params=params,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; job-agent/0.1.0)",
                "Accept": "application/json",
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data if isinstance(data, dict) else {}

    def _to_posting(self, item: dict[str, Any], client: httpx.Client) -> JobPosting | None:
        uuid = str(item.get("uuid") or "").strip()
        title = str(item.get("title") or "").strip()
        if not uuid or not title:
            return None

        company = (
            (item.get("postedCompany") or {}).get("name")
            or ((item.get("metadata") or {}).get("company") or {}).get("name")
            or "Unknown Company"
        )
        company = str(company).strip()

        raw_desc = str(item.get("description") or "")
        if len(raw_desc.strip()) < 100:
            try:
                detail = self._get_json(client, f"{_MCF_API_BASE}/{uuid}")
                raw_desc = str(detail.get("description") or raw_desc)
            except Exception as exc:
                logger.debug("Could not fetch MCF detail for %s: %s", uuid, exc)

        description = html_to_text(raw_desc)
        salary_text, salary_min, salary_max = _format_salary(item.get("salary"))
        emp_types = item.get("employmentTypes") or []
        emp_str = (
            ", ".join(str(e.get("employmentType", "")) for e in emp_types if isinstance(e, dict))
            or None
        )
        skills = [
            str(s.get("skill", "")).strip()
            for s in (item.get("skills") or [])
            if isinstance(s, dict) and s.get("skill")
        ]
        meta = item.get("metadata") or {}
        posted_at = _parse_datetime(meta.get("newPostingDate") or meta.get("createdAt"))

        districts = item.get("address", {}).get("districts") or []
        district_names = [
            str(d.get("location", ""))
            for d in districts
            if isinstance(d, dict) and d.get("location")
        ]
        location = f"Singapore ({', '.join(district_names)})" if district_names else "Singapore"
        apply_url = str(
            meta.get("jobDetailsUrl") or f"https://www.mycareersfuture.gov.sg/job/{uuid}"
        )

        return JobPosting(
            job_uid=f"mcf:{uuid}",
            source="mcf",
            source_job_id=uuid,
            company=company,
            title=title,
            location=location,
            description=description,
            apply_url=apply_url,
            salary_text=salary_text,
            salary_min_sgd=salary_min,
            salary_max_sgd=salary_max,
            employment_type=emp_str,
            posted_at=posted_at,
            skills=skills,
            dedup_key=make_dedup_key(company, title),
        )

    def fetch(self) -> list[JobPosting]:
        if not self.config.enabled:
            return []

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=20.0)
        seen_uuids: set[str] = set()
        postings: list[JobPosting] = []

        try:
            for query in self.config.queries:
                for page in range(self.config.max_pages_per_query):
                    try:
                        data = self._get_json(
                            client,
                            _MCF_API_BASE,
                            params={
                                "search": query,
                                "limit": self.config.limit_per_page,
                                "page": page,
                            },
                        )
                    except Exception as exc:
                        logger.warning("MCF query '%s' page %d failed: %s", query, page, exc)
                        break

                    results = data.get("results") or []
                    if not results:
                        break

                    for item in results:
                        if not isinstance(item, dict):
                            continue
                        uuid = str(item.get("uuid") or "").strip()
                        if not uuid or uuid in seen_uuids:
                            continue
                        seen_uuids.add(uuid)
                        posting = self._to_posting(item, client)
                        if posting is not None:
                            postings.append(posting)

                    if len(results) < self.config.limit_per_page:
                        break
                    if self.delay_seconds > 0:
                        time.sleep(self.delay_seconds)
            return postings
        finally:
            if own_client:
                client.close()
