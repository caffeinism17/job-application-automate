from __future__ import annotations

import re

from tenacity import RetryCallState

_RETRY_IN_RE = re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)(ms|s)\b", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]")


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


def is_transient_overload_error(exc: BaseException) -> bool:
    """Return True for 503/429 overload errors suitable for trying a fallback model."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(code, int) and code in {429, 503}:
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503 UNAVAILABLE",
            "429 RESOURCE_EXHAUSTED",
            "HIGH DEMAND",
            "STATUS': 'UNAVAILABLE",
        )
    )


def parse_retry_delay_seconds(exc: BaseException) -> float | None:
    """Extract server-recommended retry delay in seconds (supports both 's' and 'ms')."""
    msg = str(exc)
    in_match = _RETRY_IN_RE.search(msg)
    if in_match:
        value = float(in_match.group(1))
        unit = in_match.group(2).lower()
        seconds = value / 1000.0 if unit == "ms" else value
        return min(65.0, seconds)

    delay_match = _RETRY_DELAY_RE.search(msg)
    if delay_match:
        return min(65.0, float(delay_match.group(1)))
    return None


def gemini_retry_wait(retry_state: RetryCallState) -> float:
    """Honor Gemini RetryInfo delay when present; otherwise use exponential backoff."""
    outcome = retry_state.outcome
    exc = outcome.exception() if outcome is not None else None
    if exc is not None:
        delay = parse_retry_delay_seconds(exc)
        if delay is not None:
            return max(1.0, delay + 1.0)
    return min(24.0, 2.0 * (2 ** max(0, retry_state.attempt_number - 1)))
