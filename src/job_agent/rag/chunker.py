from __future__ import annotations

import hashlib
import re
from typing import Any

from job_agent.models import DocumentChunk, SourceType

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_RESUME_CAPS_RE = re.compile(
    r"^(SUMMARY|PROFILE|OBJECTIVE|EXPERIENCE|WORK EXPERIENCE|EMPLOYMENT|"
    r"PROJECTS|TECHNICAL PROJECTS|SELECTED PROJECTS|SKILLS|TECHNICAL SKILLS|"
    r"EDUCATION|CERTIFICATIONS|PUBLICATIONS|AWARDS|ACHIEVEMENTS|OPEN SOURCE)\s*:?\s*$",
    re.IGNORECASE,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown or plain resume text into (section_title, body) tuples."""
    sections: list[tuple[str, str]] = []
    current_title = "Overview"
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_title, body))

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        md_match = _HEADING_RE.match(line)
        if md_match:
            flush()
            current_title = md_match.group(2).strip()
            current_lines = []
            continue

        stripped = line.strip()
        if stripped and _RESUME_CAPS_RE.match(stripped) and stripped == stripped.upper():
            flush()
            current_title = stripped.rstrip(":").title()
            current_lines = []
            continue

        current_lines.append(line)

    flush()
    if not sections and text.strip():
        sections.append(("Overview", text.strip()))
    return sections


def _split_long_text(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a long section cleanly on paragraph/line boundaries with overlap."""
    if len(text) <= max_chars:
        return [text]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if buffer:
                chunks.append(buffer.strip())
                buffer = ""
            start = 0
            step = max(1, max_chars - overlap_chars)
            while start < len(para):
                end = min(len(para), start + max_chars)
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end == len(para):
                    break
                start += step
            continue

        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer.strip())
            tail = buffer[-overlap_chars:].strip() if overlap_chars > 0 and buffer else ""
            buffer = f"{tail}\n\n{para}".strip() if tail else para

    if buffer.strip():
        chunks.append(buffer.strip())
    return chunks


def chunk_document(
    *,
    doc_id: str,
    source_type: SourceType,
    source_name: str,
    text: str,
    content_hash: str | None = None,
    metadata: dict[str, Any] | None = None,
    max_chars: int = 2400,
    overlap_chars: int = 280,
) -> list[DocumentChunk]:
    """Chunk a resume or repository document into deterministic section-aware chunks."""
    resolved_hash = content_hash or sha256_text(text)
    base_meta = dict(metadata or {})
    sections = _split_into_sections(text)

    chunks: list[DocumentChunk] = []
    idx = 0
    for section_title, body in sections:
        pieces = _split_long_text(body, max_chars=max_chars, overlap_chars=overlap_chars)
        for piece in pieces:
            prefix = f"# {source_name} — {section_title}\n\n"
            content = f"{prefix}{piece}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}#chunk-{idx:04d}",
                    doc_id=doc_id,
                    source_type=source_type,
                    source_name=source_name,
                    chunk_index=idx,
                    section_title=section_title,
                    content=content,
                    content_hash=resolved_hash,
                    metadata=base_meta,
                )
            )
            idx += 1

    return chunks
