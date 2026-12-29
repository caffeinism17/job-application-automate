from __future__ import annotations

import logging
import time
from typing import Protocol

from google import genai
from google.genai import types
from tenacity import retry, retry_if_exception, stop_after_attempt

from job_agent.agent.evaluator import format_evidence_context
from job_agent.gemini_retry import (
    gemini_retry_wait,
    is_retryable_gemini_error,
    is_transient_overload_error,
)
from job_agent.models import ApplicationPacket, JobPosting, MatchEvaluation, RetrievedChunk

logger = logging.getLogger(__name__)

_WRITER_SYSTEM_PROMPT = """You are a senior engineering career advisor crafting a grounded, concise, high-signal application packet for a Singapore Software Engineer / AI Application Engineer role.

Strict anti-hallucination & privacy rules:
1. EVERY claim, metric, employer, degree, framework, and repository reference MUST be strictly grounded in the provided [RESUME:...] and [REPO:...] chunks. Never invent numbers or experience.
2. NEVER include personal phone numbers, home addresses, postal codes, NRIC/FIN, or private IDs in any output field.
3. Cover letter: 200-280 words, crisp technical engineering tone (no fluff or cliches), referencing 1-2 specific requirements from the JD and 1-2 concrete projects/repositories from the retrieved evidence.
4. `tailored_summary`: 2-3 sentence targeted resume headline/summary.
5. `resume_suggestions`: 3-5 concrete bullet tweaks tailored to the JD keywords, citing the exact source tag in `grounded_in`.
6. `repo_showcase`: map the most relevant retrieved GitHub repos to the JD with exact `repo_url` (only from evidence metadata) and crisp interview talking points.
7. `screening_qa`: 3-4 realistic Singapore tech screening questions (e.g., relevant AI/backend project, system trade-offs, why this company) with concise draft answers citing `grounded_in`.
8. `honest_gaps`: transparently note any JD requirements not covered by the retrieved evidence.
9. Respond strictly in JSON matching the requested schema.
"""


class PacketGenerator(Protocol):
    def generate(
        self,
        job: JobPosting,
        evidence_chunks: list[RetrievedChunk],
        evaluation: MatchEvaluation,
    ) -> ApplicationPacket: ...


class GeminiPacketGenerator:
    """Generates tailored, strictly grounded application packets via Gemini with 503/429 fallback."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        fallback_model: str = "gemini-3.6-flash",
        min_interval_seconds: float = 4.2,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiPacketGenerator.")
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.fallback_model = fallback_model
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

    def _call_once(self, model: str, prompt: str, job_uid: str) -> ApplicationPacket:
        self._pace()
        response = self.client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_WRITER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ApplicationPacket,
            ),
        )
        if not response.text:
            raise RuntimeError(f"Empty packet response from Gemini for job {job_uid}.")
        return ApplicationPacket.model_validate_json(response.text)

    @retry(
        stop=stop_after_attempt(5),
        wait=gemini_retry_wait,
        retry=retry_if_exception(is_retryable_gemini_error),
        reraise=True,
    )
    def _generate_with_retries(self, model: str, prompt: str, job_uid: str) -> ApplicationPacket:
        return self._call_once(model, prompt, job_uid)

    def generate(
        self,
        job: JobPosting,
        evidence_chunks: list[RetrievedChunk],
        evaluation: MatchEvaluation,
    ) -> ApplicationPacket:
        context = format_evidence_context(evidence_chunks)
        prompt = (
            f"### Target Role\n"
            f"Title: {job.title}\n"
            f"Company: {job.company}\n"
            f"Location: {job.location}\n"
            f"Apply URL: {job.apply_url}\n"
            f"Description:\n{job.description[:5500]}\n\n"
            f"### Match Evaluation Summary\n"
            f"Score: {evaluation.overall_score}/100 ({evaluation.verdict})\n"
            f"Matched Skills: {', '.join(evaluation.matched_skills)}\n"
            f"Gaps: {', '.join(evaluation.missing_skills_or_gaps)}\n"
            f"Rationale: {evaluation.rationale}\n\n"
            f"### Retrieved Candidate Evidence (RAG)\n{context or '(No evidence chunks retrieved)'}"
        )
        try:
            return self._generate_with_retries(self.model, prompt, job.job_uid)
        except Exception as exc:
            if (
                is_transient_overload_error(exc)
                and self.fallback_model
                and self.fallback_model != self.model
            ):
                logger.warning(
                    "Model '%s' unavailable for packet %s; falling back to '%s'.",
                    self.model,
                    job.job_uid,
                    self.fallback_model,
                )
                return self._call_once(self.fallback_model, prompt, job.job_uid)
            raise
