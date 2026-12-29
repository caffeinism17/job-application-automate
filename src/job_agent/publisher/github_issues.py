from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import httpx

from job_agent.models import ApplicationPacket, JobPosting, MatchEvaluation
from job_agent.publisher.pii import scrub_pii

logger = logging.getLogger(__name__)

_GITHUB_API = "https://api.github.com"

LABEL_DEFINITIONS: dict[str, tuple[str, str]] = {
    "status:new": ("1D76DB", "New matched job pending review"),
    "status:applied": ("0E8A16", "Application submitted"),
    "status:interview": ("FBCA04", "Interview in progress"),
    "status:skipped": ("6A737D", "Reviewed and skipped"),
    "match:high": ("0E8A16", "High match score (>= 85/100)"),
    "match:medium": ("D93F0B", "Good match score (70-84/100)"),
    "source:mcf": ("5319E7", "Discovered on MyCareersFuture"),
    "source:ats": ("006B75", "Discovered on company ATS board"),
    "source:adzuna": ("1F883D", "Discovered via Adzuna Jobs API"),
    "source:jsearch": ("0969DA", "Discovered via JSearch (Google for Jobs)"),
    "source:jobspy": ("C2E0C6", "Discovered via JobSpy (LinkedIn/Indeed)"),
    "flag:sc-pr-only": ("B60205", "Posting indicates Singapore Citizen / PR or clearance required"),
    "flag:no-sponsorship": ("E99695", "Posting states no visa/EP sponsorship"),
}


def compute_labels(
    job: JobPosting,
    evaluation: MatchEvaluation,
    high_match_threshold: int = 85,
) -> list[str]:
    labels = ["status:new"]
    if evaluation.overall_score >= high_match_threshold:
        labels.append("match:high")
    else:
        labels.append("match:medium")
    labels.append(f"source:{job.source}")

    effective_flag = (
        evaluation.work_auth_flag if evaluation.work_auth_flag != "none" else job.work_auth_flag
    )
    if effective_flag == "sc_pr_only":
        labels.append("flag:sc-pr-only")
    elif effective_flag == "no_sponsorship":
        labels.append("flag:no-sponsorship")
    return labels


def _work_auth_badge(job: JobPosting, evaluation: MatchEvaluation) -> str:
    flag = evaluation.work_auth_flag if evaluation.work_auth_flag != "none" else job.work_auth_flag
    if flag == "sc_pr_only":
        return "⚠️ SC / PR or Security Clearance indicated"
    if flag == "no_sponsorship":
        return "⚠️ No Visa / EP Sponsorship stated"
    return "✅ None stated"


def render_issue_title(job: JobPosting, evaluation: MatchEvaluation) -> str:
    return scrub_pii(f"[{evaluation.overall_score}/100] {job.title} — {job.company}")[:240]


def render_issue_body(
    job: JobPosting,
    evaluation: MatchEvaluation,
    packet: ApplicationPacket,
    rag_similarity: float,
) -> str:
    sub = evaluation.subscores
    posted_str = job.posted_at.strftime("%Y-%m-%d") if job.posted_at else "Unknown"
    apply_link = f"[Apply Directly]({job.apply_url})" if job.apply_url else "N/A"
    matched_skills = ", ".join(f"`{s}`" for s in evaluation.matched_skills) or "None listed"
    gaps = evaluation.missing_skills_or_gaps or packet.honest_gaps
    gaps_md = "\n".join(f"- {g}" for g in gaps) if gaps else "- No major gaps flagged."

    repos = packet.repo_showcase or evaluation.recommended_repos
    if repos:
        repo_rows = []
        for repo in repos:
            name_cell = (
                f"[{repo.repo_name}]({repo.repo_url})" if repo.repo_url else f"`{repo.repo_name}`"
            )
            reason = repo.relevance_reason.replace("|", "\\|")
            talking = repo.talking_point.replace("|", "\\|")
            repo_rows.append(f"| {name_cell} | {reason} | {talking} |")
        repos_md = (
            "| Repository | Why It Matches | Interview Talking Point |\n"
            "| :--- | :--- | :--- |\n" + "\n".join(repo_rows)
        )
    else:
        repos_md = "_No specific GitHub repositories matched this role._"

    resume_items = (
        "\n".join(
            f"- **{s.section}:** {s.suggestion} _({s.grounded_in})_"
            for s in packet.resume_suggestions
        )
        or "- No additional resume tweaks suggested."
    )

    qa_items = (
        "\n\n".join(
            f"**Q: {qa.question}**\n> {qa.answer}\n\n_Grounded in: {qa.grounded_in}_"
            for qa in packet.screening_qa
        )
        or "_No screening Q&A generated._"
    )

    sources_md = ", ".join(f"`{src}`" for src in packet.grounding_sources) or "N/A"

    raw_body = f"""## Overview

| Field | Details |
| :--- | :--- |
| **Company** | {job.company} |
| **Role** | {job.title} |
| **Location** | {job.location} |
| **Salary** | {job.salary_text or "Not disclosed"} |
| **Employment** | {job.employment_type or "Not specified"} |
| **Posted** | {posted_str} |
| **Source** | `{job.source.upper()}` |
| **Match Score** | **{evaluation.overall_score}/100** (`{evaluation.verdict}`) · RAG sim `{rag_similarity:.3f}` |
| **Work Auth** | {_work_auth_badge(job, evaluation)} |
| **Action** | {apply_link} |

### Application Checklist
- [ ] Reviewed job description & eligibility
- [ ] Applied suggested resume highlights
- [ ] Submitted application
- [ ] Followed up

---

## Match Breakdown & Honest Gap Analysis

| Dimension | Score |
| :--- | :---: |
| Skills Match | {sub.skills_match}/100 |
| Experience Match | {sub.experience_match}/100 |
| AI / Domain Fit | {sub.ai_domain_fit}/100 |
| Project Relevance | {sub.project_relevance}/100 |

**Rationale:** {evaluation.rationale}

**Matched Skills:** {matched_skills}

**Honest Gaps / Watch-outs:**
{gaps_md}

---

## Relevant GitHub Projects Showcase

{repos_md}

---

## Tailored Cover Letter

{packet.cover_letter}

---

<details>
<summary><strong>Suggested Resume Summary & Bullet Tweaks</strong></summary>

### Tailored Summary
{packet.tailored_summary}

### Bullet Suggestions
{resume_items}

</details>

<details>
<summary><strong>Draft Screening Q&A</strong></summary>

{qa_items}

</details>

---
<sub>Grounded in: {sources_md} · Job UID: `{job.job_uid}` · Generated by `job-agent` (PII-scrubbed).</sub>
"""
    return scrub_pii(raw_body)


def _slugify_filename(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:72] or "job"


def write_dry_run_packet(
    output_dir: Path,
    job: JobPosting,
    evaluation: MatchEvaluation,
    packet: ApplicationPacket,
    rag_similarity: float,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    title = render_issue_title(job, evaluation)
    body = render_issue_body(job, evaluation, packet, rag_similarity)
    filename = (
        f"{evaluation.overall_score:03d}_{_slugify_filename(job.company + '-' + job.title)}.md"
    )
    path = output_dir / filename
    path.write_text(f"# {title}\n\n{body}\n", encoding="utf-8")
    return path


class GitHubIssuePublisher:
    """Publishes matched Singapore jobs as labeled GitHub Issues."""

    def __init__(
        self,
        repo: str,
        token: str,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.repo = repo.strip()
        self.token = token.strip()
        self._external_client = client
        self._labels_ensured = False

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "job-agent/0.1.0",
        }

    def ensure_labels(self) -> None:
        if self._labels_ensured or not self.repo or not self.token:
            return
        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=20.0)
        try:
            resp = client.get(
                f"{_GITHUB_API}/repos/{self.repo}/labels",
                params={"per_page": 100},
                headers=self._headers(),
            )
            existing = {item["name"] for item in resp.json()} if resp.status_code == 200 else set()
            for name, (color, description) in LABEL_DEFINITIONS.items():
                if name in existing:
                    continue
                create_resp = client.post(
                    f"{_GITHUB_API}/repos/{self.repo}/labels",
                    headers=self._headers(),
                    json={"name": name, "color": color, "description": description},
                )
                if create_resp.status_code not in {200, 201, 422}:
                    logger.warning(
                        "Could not create label '%s': HTTP %d", name, create_resp.status_code
                    )
            self._labels_ensured = True
        finally:
            if own_client:
                client.close()

    def publish(
        self,
        job: JobPosting,
        evaluation: MatchEvaluation,
        packet: ApplicationPacket,
        rag_similarity: float,
        *,
        high_match_threshold: int = 85,
    ) -> tuple[int, str]:
        if not self.repo or not self.token:
            raise ValueError(
                "GITHUB_REPOSITORY (or TARGET_ISSUES_REPO) and GITHUB_TOKEN are required to publish issues."
            )
        self.ensure_labels()
        title = render_issue_title(job, evaluation)
        body = render_issue_body(job, evaluation, packet, rag_similarity)
        labels = compute_labels(job, evaluation, high_match_threshold=high_match_threshold)

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=20.0)
        try:
            payload: dict[str, Any] = {"title": title, "body": body, "labels": labels}
            resp = client.post(
                f"{_GITHUB_API}/repos/{self.repo}/issues",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return int(data["number"]), str(data["html_url"])
        finally:
            if own_client:
                client.close()
