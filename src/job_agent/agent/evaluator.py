from __future__ import annotations

import re
import time
from typing import Protocol

from google import genai
from google.genai import types
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt

from job_agent.models import JobPosting, MatchEvaluation, RetrievedChunk

_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]")

_EVAL_SYSTEM_PROMPT = """You are a rigorous Singapore technical hiring evaluator.
Evaluate how well the candidate matches the given Singapore job posting strictly using ONLY the provided retrieved evidence chunks from the candidate's resume ([RESUME:...]) and GitHub repositories ([REPO:...]).

Scoring rubric (0-100):
- 85-100 (strong_match): Strong alignment on core tech stack, role scope, seniority, and demonstrable GitHub/production experience.
- 70-84 (good_match): Solid fit on most core requirements with 1-2 bridgeable gaps.
- 50-69 (weak_match): Partial overlap, missing several must-have skills or wrong seniority/domain.
- 0-49 (mismatch): Poor alignment.

Rules:
1. NEVER hallucinate skills, employers, metrics, or repositories not present in the evidence chunks.
2. Flag honest gaps clearly in `missing_skills_or_gaps`.
3. For `recommended_repos`, only list repositories that appear in [REPO:...] chunks and copy their exact `repo_url` if shown in metadata.
4. Set `work_auth_flag` to `sc_pr_only` if the JD requires Singapore Citizen / PR / security clearance, `no_sponsorship` if it explicitly states no EP/visa sponsorship, otherwise `none`.
5. Respond strictly in JSON matching the requested schema.
"""


def format_evidence_context(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for chunk in chunks:
        repo_url = chunk.metadata.get("repo_url", "")
        url_line = f"\nRepo URL: {repo_url}" if repo_url else ""
        blocks.append(
            f"{chunk.citation_tag} (dense={chunk.dense_score:.3f}, rrf={chunk.rrf_score:.4f})"
            f"{url_line}\n{chunk.content[:2000]}"
        )
    return "\n\n---\n\n".join(blocks)


def is_retryable_gemini_error(exc: BaseException) -> bool:
    """Skip retries on non-429 4xx client errors (e.g., 400 invalid arg, 404 model not found)."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and 400 <= code < 500 and code != 429:
        return False
    msg = str(exc)
    return not any(
        token in msg
        for token in (
            "400 INVALID_ARGUMENT",
            "401 UNAUTHENTICATED",
            "403 PERMISSION_DENIED",
            "404 NOT_FOUND",
        )
    )


def parse_retry_delay_seconds(exc: BaseException) -> float | None:
    """Extract server-recommended retry delay in seconds from a Gemini 429 error."""
    msg = str(exc)
    match = _RETRY_IN_RE.search(msg) or _RETRY_DELAY_RE.search(msg)
    if not match:
        return None
    return min(65.0, float(match.group(1)))


def gemini_retry_wait(retry_state: RetryCallState) -> float:
    """Honor Gemini RetryInfo delay when present; otherwise use exponential backoff."""
    outcome = retry_state.outcome
    exc = outcome.exception() if outcome is not None else None
    if exc is not None:
        delay = parse_retry_delay_seconds(exc)
        if delay is not None:
            return delay + 1.0
    return min(24.0, 2.0 * (2 ** max(0, retry_state.attempt_number - 1)))


class MatchEvaluator(Protocol):
    def evaluate(
        self, job: JobPosting, evidence_chunks: list[RetrievedChunk]
    ) -> MatchEvaluation: ...


class GeminiMatchEvaluator:
    """Evaluates job fit via Gemini structured JSON outputs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        min_interval_seconds: float = 4.2,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiMatchEvaluator.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.min_interval_seconds = min_interval_seconds
        self._last_call_at: float | None = None

    def _pace(self) -> None:
        if self.min_interval_seconds <= 0.0:
            return
        if self._last_call_at is not None:
            elapsed = time.monotonic() - self._last_call_at
            remaining = self.min_interval_seconds - elapsed
            if remaining > 0.0:
                time.sleep(remaining)
        self._last_call_at = time.monotonic()

    @retry(
        stop=stop_after_attempt(5),
        wait=gemini_retry_wait,
        retry=retry_if_exception(is_retryable_gemini_error),
        reraise=True,
    )
    def evaluate(self, job: JobPosting, evidence_chunks: list[RetrievedChunk]) -> MatchEvaluation:
        self._pace()
        context = format_evidence_context(evidence_chunks)
        prompt = (
            f"### Job Posting\n"
            f"Title: {job.title}\n"
            f"Company: {job.company}\n"
            f"Location: {job.location}\n"
            f"Salary: {job.salary_text or 'Not listed'}\n"
            f"Employment Type: {job.employment_type or 'Not listed'}\n"
            f"Regex Work-Auth Hint: {job.work_auth_flag}\n"
            f"Skills: {', '.join(job.skills) if job.skills else 'Not listed'}\n\n"
            f"Description:\n{job.description[:6000]}\n\n"
            f"### Retrieved Candidate Evidence (RAG)\n{context or '(No evidence chunks retrieved)'}"
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_EVAL_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=MatchEvaluation,
            ),
        )
        if not response.text:
            raise RuntimeError(f"Empty evaluation response from Gemini for job {job.job_uid}.")
        return MatchEvaluation.model_validate_json(response.text)
