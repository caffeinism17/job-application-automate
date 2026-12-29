from __future__ import annotations

import re

# Preserve HTTP/HTTPS URLs so numeric job IDs inside apply links are never redacted.
_URL_SPLIT_RE = re.compile(r"(https?://[^\s)\]>]+)")

# Singapore NRIC / FIN (e.g., S1234567A, T0123456B, F1234567C, G1234567D, M1234567E)
_NRIC_RE = re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.IGNORECASE)

# Singapore phone numbers (+65 9123 4567, +65-81234567, 9123 4567, 6123-4567).
# Require non-digit boundaries on both sides so longer IDs (e.g., 10-digit LinkedIn IDs) stay intact.
_SG_PHONE_RE = re.compile(r"(?<!\d)(?:\+?65[\s-]?)?[689]\d{3}[\s-]?\d{4}(?!\d)")

# Generic international phone numbers (+1 415-555-0199, etc.)
_INTL_PHONE_RE = re.compile(
    r"(?<![\w/])\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}(?!\d)"
)

# Singapore 6-digit postal code pattern ("Singapore 123456", "S(123456)")
_SG_POSTAL_RE = re.compile(r"\b(?:singapore|s)\s*\(?\d{6}\)?\b", re.IGNORECASE)


def _scrub_segment(segment: str) -> str:
    cleaned = _NRIC_RE.sub("[REDACTED-ID]", segment)
    cleaned = _SG_POSTAL_RE.sub("Singapore", cleaned)
    cleaned = _INTL_PHONE_RE.sub("[REDACTED-PHONE]", cleaned)
    cleaned = _SG_PHONE_RE.sub("[REDACTED-PHONE]", cleaned)
    return cleaned


def scrub_pii(text: str) -> str:
    """Redact common personal identifiers while leaving HTTP/HTTPS URLs untouched."""
    if not text:
        return text
    parts = _URL_SPLIT_RE.split(text)
    for idx in range(0, len(parts), 2):
        parts[idx] = _scrub_segment(parts[idx])
    return "".join(parts)
