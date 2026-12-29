from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from job_agent.config import ATSSourceConfig
from job_agent.models import JobPosting
from job_agent.sources.base import html_to_text, is_singapore_location, make_dedup_key

logger = logging.getLogger(__name__)


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _parse_epoch_ms(raw: int | float | None) -> datetime | None:
    if raw is None:
        return None
    try:
        return datetime.fromtimestamp(float(raw) / 1000.0, tz=UTC)
    except (ValueError, OverflowError):
        return None


def _display_company(slug: str) -> str:
    return slug.replace("-", " ").replace("_", " ").title()


class ATSSource:
    """Public JSON job board fetcher for Greenhouse, Lever, and Ashby."""

    name = "ats"

    def __init__(
        self,
        config: ATSSourceConfig,
        location_keywords: list[str] | None = None,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.location_keywords = location_keywords or ["singapore", ", sg", "(sg)", "sg -"]
        self._external_client = client

    def _fetch_greenhouse(self, client: httpx.Client, slug: str) -> list[JobPosting]:
        url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs"
        resp = client.get(url, params={"content": "true"})
        if resp.status_code == 404:
            logger.warning("Greenhouse board '%s' returned 404 (skipping).", slug)
            return []
        resp.raise_for_status()
        company = _display_company(slug)
        postings: list[JobPosting] = []
        for job in resp.json().get("jobs", []):
            loc_name = str((job.get("location") or {}).get("name") or "")
            if not is_singapore_location(loc_name, self.location_keywords):
                continue
            job_id = str(job.get("id", "")).strip()
            title = str(job.get("title", "")).strip()
            if not job_id or not title:
                continue
            postings.append(
                JobPosting(
                    job_uid=f"ats:greenhouse:{slug}:{job_id}",
                    source="ats",
                    source_job_id=f"greenhouse:{slug}:{job_id}",
                    company=company,
                    title=title,
                    location=loc_name,
                    description=html_to_text(str(job.get("content") or "")),
                    apply_url=str(job.get("absolute_url") or ""),
                    posted_at=_parse_iso(job.get("updated_at")),
                    dedup_key=make_dedup_key(company, title),
                )
            )
        return postings

    def _fetch_lever(self, client: httpx.Client, slug: str) -> list[JobPosting]:
        url = f"https://api.lever.co/v0/postings/{slug}"
        resp = client.get(url, params={"mode": "json"})
        if resp.status_code == 404:
            logger.warning("Lever board '%s' returned 404 (skipping).", slug)
            return []
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, list):
            return []
        company = _display_company(slug)
        postings: list[JobPosting] = []
        for job in data:
            categories = job.get("categories") or {}
            loc_name = str(categories.get("location") or "")
            all_locs = " ".join(str(x) for x in (categories.get("allLocations") or []))
            combined_loc = f"{loc_name} {all_locs}".strip()
            if not is_singapore_location(combined_loc, self.location_keywords):
                continue
            job_id = str(job.get("id", "")).strip()
            title = str(job.get("text", "")).strip()
            if not job_id or not title:
                continue
            desc = str(job.get("descriptionPlain") or "") or html_to_text(
                str(job.get("description") or "")
            )
            postings.append(
                JobPosting(
                    job_uid=f"ats:lever:{slug}:{job_id}",
                    source="ats",
                    source_job_id=f"lever:{slug}:{job_id}",
                    company=company,
                    title=title,
                    location=loc_name or "Singapore",
                    description=desc,
                    apply_url=str(job.get("applyUrl") or job.get("hostedUrl") or ""),
                    employment_type=str(categories.get("commitment") or "") or None,
                    posted_at=_parse_epoch_ms(job.get("createdAt")),
                    dedup_key=make_dedup_key(company, title),
                )
            )
        return postings

    def _ashby_is_sg(self, job: dict[str, Any]) -> tuple[bool, str]:
        primary = str(job.get("location") or "")
        addr = (job.get("address") or {}).get("postalAddress") or {}
        country = str(addr.get("addressCountry") or "")
        locality = str(addr.get("addressLocality") or "")
        candidates = [primary, country, locality]
        for sec in job.get("secondaryLocations") or []:
            if isinstance(sec, dict):
                candidates.append(str(sec.get("location") or ""))
                sec_addr = sec.get("address") or {}
                candidates.append(str(sec_addr.get("addressCountry") or ""))
                candidates.append(str(sec_addr.get("addressLocality") or ""))
        joined = " | ".join(c for c in candidates if c)
        if is_singapore_location(joined, self.location_keywords):
            return True, primary or "Singapore"
        return False, primary

    def _fetch_ashby(self, client: httpx.Client, slug: str) -> list[JobPosting]:
        url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
        resp = client.get(url, params={"includeCompensation": "true"})
        if resp.status_code == 404:
            logger.warning("Ashby board '%s' returned 404 (skipping).", slug)
            return []
        resp.raise_for_status()
        company = _display_company(slug)
        postings: list[JobPosting] = []
        for job in resp.json().get("jobs", []):
            is_sg, loc_label = self._ashby_is_sg(job)
            if not is_sg:
                continue
            job_id = str(job.get("id") or job.get("jobUrl") or "").strip()
            title = str(job.get("title") or "").strip()
            if not job_id or not title:
                continue
            desc = str(job.get("descriptionPlain") or "") or html_to_text(
                str(job.get("descriptionHtml") or "")
            )
            comp = job.get("compensation") or {}
            salary_text = str(comp.get("compensationTierSummary") or "") or None
            postings.append(
                JobPosting(
                    job_uid=f"ats:ashby:{slug}:{job_id}",
                    source="ats",
                    source_job_id=f"ashby:{slug}:{job_id}",
                    company=company,
                    title=title,
                    location=loc_label,
                    description=desc,
                    apply_url=str(job.get("applyUrl") or job.get("jobUrl") or ""),
                    salary_text=salary_text,
                    employment_type=str(job.get("employmentType") or "") or None,
                    posted_at=_parse_iso(job.get("publishedAt")),
                    dedup_key=make_dedup_key(company, title),
                )
            )
        return postings

    def fetch(self) -> list[JobPosting]:
        if not self.config.enabled:
            return []

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=20.0,
            headers={"User-Agent": "job-agent/0.1.0", "Accept": "application/json"},
        )
        postings: list[JobPosting] = []
        try:
            for provider, slugs, fn in (
                ("greenhouse", self.config.greenhouse, self._fetch_greenhouse),
                ("lever", self.config.lever, self._fetch_lever),
                ("ashby", self.config.ashby, self._fetch_ashby),
            ):
                for slug in slugs:
                    try:
                        found = fn(client, slug)
                        postings.extend(found)
                    except Exception as exc:
                        logger.warning("ATS %s/%s failed: %s", provider, slug, exc)
            return postings
        finally:
            if own_client:
                client.close()
