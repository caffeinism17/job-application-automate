from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from job_agent.config import JSearchSourceConfig
from job_agent.models import JobPosting
from job_agent.sources.base import make_dedup_key

logger = logging.getLogger(__name__)

_JSEARCH_SEARCH_URL = "https://jsearch.p.rapidapi.com/search"
_JSEARCH_HOST = "jsearch.p.rapidapi.com"


def _parse_posted_at(item: dict[str, Any]) -> datetime | None:
    raw_iso = item.get("job_posted_at_datetime_utc")
    if isinstance(raw_iso, str) and raw_iso.strip():
        try:
            dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
    raw_ts = item.get("job_posted_at_timestamp")
    if isinstance(raw_ts, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw_ts), tz=UTC)
        except (ValueError, OverflowError):
            pass
    return None


def _format_salary(item: dict[str, Any]) -> str | None:
    raw_str = str(item.get("job_salary_string") or "").strip()
    if raw_str:
        return raw_str
    s_min = item.get("job_min_salary")
    s_max = item.get("job_max_salary")
    period = str(item.get("job_salary_period") or "").strip()
    if isinstance(s_min, (int, float)) and isinstance(s_max, (int, float)):
        base = f"{int(s_min):,} - {int(s_max):,}"
        return f"{base} / {period}" if period else base
    if isinstance(s_min, (int, float)):
        return f"{int(s_min):,}+" + (f" / {period}" if period else "")
    return None


def _extract_monthly_sgd(item: dict[str, Any]) -> tuple[int | None, int | None]:
    country = str(item.get("job_country") or "").strip().upper()
    salary_str = str(item.get("job_salary_string") or "").upper()
    if country != "SG" and "SGD" not in salary_str and "S$" not in salary_str:
        return None, None
    period = str(item.get("job_salary_period") or "").strip().upper()
    if period in {"HOUR", "HOURLY", "DAY", "DAILY"}:
        return None, None

    def _to_monthly(val: Any) -> int | None:
        if not isinstance(val, (int, float)):
            return None
        if period in {"YEAR", "YEARLY", "ANNUAL"} or (not period and val >= 25_000):
            return int(val / 12)
        if period in {"MONTH", "MONTHLY"} or (not period and val < 25_000):
            return int(val)
        return None

    return _to_monthly(item.get("job_min_salary")), _to_monthly(item.get("job_max_salary"))


def _format_location(item: dict[str, Any]) -> str:
    raw_loc = str(item.get("job_location") or "").strip()
    if raw_loc:
        return raw_loc
    parts = [
        str(item.get("job_city") or "").strip(),
        str(item.get("job_state") or "").strip(),
        str(item.get("job_country") or "").strip(),
    ]
    joined = ", ".join(p for p in parts if p)
    return joined or "Singapore"


class JSearchSource:
    """RapidAPI JSearch client (aggregates LinkedIn, Indeed, Glassdoor, etc. via Google for Jobs)."""

    name = "jsearch"

    def __init__(
        self,
        config: JSearchSourceConfig,
        *,
        rapidapi_key: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.rapidapi_key = rapidapi_key.strip()
        self._external_client = client

    def fetch(self) -> list[JobPosting]:
        if not self.config.enabled:
            return []
        if not self.rapidapi_key:
            logger.info("RAPIDAPI_KEY not configured; skipping JSearch source.")
            return []

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=25.0)
        headers = {
            "x-rapidapi-key": self.rapidapi_key,
            "x-rapidapi-host": _JSEARCH_HOST,
            "Accept": "application/json",
        }
        seen_ids: set[str] = set()
        postings: list[JobPosting] = []

        try:
            for query in self.config.queries:
                params: dict[str, Any] = {
                    "query": query,
                    "page": "1",
                    "num_pages": str(self.config.num_pages),
                    "date_posted": self.config.date_posted,
                    "country": self.config.country,
                }
                if self.config.employment_types.strip():
                    params["employment_types"] = self.config.employment_types.strip()

                try:
                    resp = client.get(_JSEARCH_SEARCH_URL, headers=headers, params=params)
                    resp.raise_for_status()
                    payload = resp.json()
                except Exception as exc:
                    logger.warning("JSearch query '%s' failed: %s", query, exc)
                    continue

                for item in payload.get("data") or []:
                    if not isinstance(item, dict):
                        continue
                    job_id = str(item.get("job_id") or "").strip()
                    title = str(item.get("job_title") or "").strip()
                    if not job_id or not title or job_id in seen_ids:
                        continue
                    seen_ids.add(job_id)

                    company = str(item.get("employer_name") or "").strip() or "Unknown Company"
                    apply_url = str(
                        item.get("job_apply_link") or item.get("job_google_link") or ""
                    ).strip()
                    emp_type = str(item.get("job_employment_type") or "").strip() or None

                    sal_min_sgd, sal_max_sgd = _extract_monthly_sgd(item)
                    postings.append(
                        JobPosting(
                            job_uid=f"jsearch:{job_id}",
                            source="jsearch",
                            source_job_id=job_id,
                            company=company,
                            title=title,
                            location=_format_location(item),
                            description=str(item.get("job_description") or "").strip(),
                            apply_url=apply_url,
                            salary_text=_format_salary(item),
                            salary_min_sgd=sal_min_sgd,
                            salary_max_sgd=sal_max_sgd,
                            employment_type=emp_type,
                            posted_at=_parse_posted_at(item),
                            dedup_key=make_dedup_key(company, title),
                        )
                    )
            return postings
        finally:
            if own_client:
                client.close()
