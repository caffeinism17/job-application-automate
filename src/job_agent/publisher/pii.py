from __future__ import annotations

import re

# Singapore NRIC / FIN (e.g., S1234567A, T0123456B, F1234567C, G1234567D, M1234567E)
_NRIC_RE = re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.IGNORECASE)

# Singapore phone numbers (+65 9123 4567, +65-81234567, 9123 4567, 6123-4567)
_SG_PHONE_RE = re.compile(r"(?:\+?65[\s-]?)?[689]\d{3}[\s-]?\d{4}\b")

# Generic international phone numbers (+1 415-555-0199, etc.)
_INTL_PHONE_RE = re.compile(r"\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?\d{3,4}[\s.-]?\d{3,4}\b")

# Singapore 6-digit postal code pattern ("Singapore 123456", "S(123456)")
_SG_POSTAL_RE = re.compile(r"\b(?:singapore|s)\s*\(?\d{6}\)?\b", re.IGNORECASE)


def scrub_pii(text: str) -> str:
    """Redact common personal identifiers before publishing content to public GitHub Issues."""
    if not text:
        return text
    cleaned = _NRIC_RE.sub("[REDACTED-ID]", text)
    cleaned = _SG_POSTAL_RE.sub("Singapore", cleaned)
    cleaned = _INTL_PHONE_RE.sub("[REDACTED-PHONE]", cleaned)
    cleaned = _SG_PHONE_RE.sub("[REDACTED-PHONE]", cleaned)
    return cleaned
