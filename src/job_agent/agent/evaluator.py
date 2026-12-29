from __future__ import annotations

from typing import Protocol

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from job_agent.models import JobPosting, MatchEvaluation, RetrievedChunk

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


class MatchEvaluator(Protocol):
    def evaluate(
        self, job: JobPosting, evidence_chunks: list[RetrievedChunk]
    ) -> MatchEvaluation: ...


class GeminiMatchEvaluator:
    """Evaluates job fit via Gemini structured JSON outputs."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiMatchEvaluator.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=12),
        retry=retry_if_exception(is_retryable_gemini_error),
        reraise=True,
    )
    def evaluate(self, job: JobPosting, evidence_chunks: list[RetrievedChunk]) -> MatchEvaluation:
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
