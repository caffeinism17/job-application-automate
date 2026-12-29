from __future__ import annotations

import re
from typing import Protocol

from bs4 import BeautifulSoup

from job_agent.models import JobPosting

_CORP_SUFFIX_RE = re.compile(
    r"\b(pte\.?\s*ltd\.?|private\s+limited|limited|ltd\.?|inc\.?|llc|corp\.?|corporation|"
    r"singapore|sg|apac|asia\s+pacific|holdings)\b",
    re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class JobSource(Protocol):
    name: str

    def fetch(self) -> list[JobPosting]: ...


def html_to_text(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def normalize_token(value: str) -> str:
    lowered = value.lower()
    lowered = _CORP_SUFFIX_RE.sub(" ", lowered)
    return _NON_ALNUM_RE.sub(" ", lowered).strip()


def make_dedup_key(company: str, title: str) -> str:
    norm_company = normalize_token(company) or "unknown"
    norm_title = normalize_token(title) or "unknown"
    return f"{norm_company}::{norm_title}"


def is_singapore_location(location_text: str, location_keywords: list[str]) -> bool:
    if not location_text:
        return False
    lowered = location_text.lower()
    return any(kw.lower() in lowered for kw in location_keywords)
