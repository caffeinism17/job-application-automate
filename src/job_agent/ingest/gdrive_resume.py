from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from google.auth.transport.requests import Request
from google.oauth2 import service_account
from pypdf import PdfReader

from job_agent.models import IngestResult
from job_agent.rag.chunker import chunk_document, sha256_text
from job_agent.rag.embeddings import EmbeddingProvider
from job_agent.rag.store_base import NAMESPACE_RESUME, VectorStore

logger = logging.getLogger(__name__)

_DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
_DRIVE_API_BASE = "https://www.googleapis.com/drive/v3"
_GOOGLE_DOC_MIME = "application/vnd.google-apps.document"


def extract_pdf_text(pdf_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append(extracted.strip())
    return "\n\n".join(pages)


def _slugify_doc_id(prefix: str, raw: str) -> str:
    clean = "".join(ch.lower() if ch.isalnum() else "-" for ch in raw).strip("-")
    while "--" in clean:
        clean = clean.replace("--", "-")
    return f"{prefix}:{clean[:64] or 'doc'}"


def _build_gdrive_access_token(service_account_json: str) -> str:
    info = json.loads(service_account_json)
    creds = service_account.Credentials.from_service_account_info(info, scopes=_DRIVE_SCOPES)
    creds.refresh(Request())
    if not creds.token:
        raise RuntimeError("Failed to obtain Google Drive OAuth access token from service account.")
    return str(creds.token)


def fetch_gdrive_resume(
    *,
    service_account_json: str,
    file_id: str,
    client: httpx.Client | None = None,
    access_token: str | None = None,
) -> tuple[str, str, str, dict[str, Any]]:
    """Fetch a resume (Google Doc, PDF, Markdown, or TXT) from Google Drive via REST v3."""
    token = access_token or _build_gdrive_access_token(service_account_json)
    headers = {"Authorization": f"Bearer {token}"}
    own_client = client is None
    http = client or httpx.Client(timeout=30.0)

    try:
        meta_resp = http.get(
            f"{_DRIVE_API_BASE}/files/{file_id}",
            params={"fields": "id,name,mimeType,modifiedTime,md5Checksum"},
            headers=headers,
        )
        meta_resp.raise_for_status()
        meta = meta_resp.json()
        name = str(meta.get("name", f"resume-{file_id}"))
        mime = str(meta.get("mimeType", ""))

        if mime == _GOOGLE_DOC_MIME:
            export_resp = http.get(
                f"{_DRIVE_API_BASE}/files/{file_id}/export",
                params={"mimeType": "text/markdown"},
                headers=headers,
            )
            if export_resp.status_code in {400, 415}:
                export_resp = http.get(
                    f"{_DRIVE_API_BASE}/files/{file_id}/export",
                    params={"mimeType": "text/plain"},
                    headers=headers,
                )
            export_resp.raise_for_status()
            text = export_resp.text
        else:
            dl_resp = http.get(
                f"{_DRIVE_API_BASE}/files/{file_id}",
                params={"alt": "media"},
                headers=headers,
            )
            dl_resp.raise_for_status()
            if mime == "application/pdf" or name.lower().endswith(".pdf"):
                text = extract_pdf_text(dl_resp.content)
            else:
                text = dl_resp.content.decode("utf-8", errors="replace")

        doc_id = f"gdrive:{file_id}"
        doc_meta = {
            "origin": "google_drive",
            "file_id": file_id,
            "file_name": name,
            "mime_type": mime,
            "modified_time": str(meta.get("modifiedTime", "")),
        }
        return doc_id, name, text.strip(), doc_meta
    finally:
        if own_client:
            http.close()


def load_local_resumes(resume_dir: Path) -> list[tuple[str, str, str, dict[str, Any]]]:
    """Load local .pdf/.md/.txt resumes from resume_dir for local-only testing."""
    if not resume_dir.exists():
        return []
    supported = [
        p
        for p in sorted(resume_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".pdf", ".md", ".txt"}
    ]
    if not supported:
        return []

    docs: list[tuple[str, str, str, dict[str, Any]]] = []
    for path in supported:
        if path.suffix.lower() == ".pdf":
            text = extract_pdf_text(path.read_bytes())
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        if not text.strip():
            logger.warning("Skipping empty resume file: %s", path)
            continue
        doc_id = _slugify_doc_id("resume", path.stem)
        docs.append(
            (
                doc_id,
                path.name,
                text.strip(),
                {"origin": "local", "file_name": path.name},
            )
        )
    return docs


def ingest_resume(
    *,
    store: VectorStore,
    embedder: EmbeddingProvider,
    resume_dir: Path,
    gdrive_service_account_json: str = "",
    gdrive_resume_file_id: str = "",
    rebuild: bool = False,
    http_client: httpx.Client | None = None,
    gdrive_access_token: str | None = None,
) -> IngestResult:
    """Incrementally ingest resume from Google Drive (preferred) or local profile/resume/."""
    result = IngestResult(namespace=NAMESPACE_RESUME)
    docs: list[tuple[str, str, str, dict[str, Any]]] = []

    if gdrive_service_account_json.strip() and gdrive_resume_file_id.strip():
        logger.info("Fetching resume from Google Drive file ID '%s'...", gdrive_resume_file_id)
        docs.append(
            fetch_gdrive_resume(
                service_account_json=gdrive_service_account_json,
                file_id=gdrive_resume_file_id.strip(),
                client=http_client,
                access_token=gdrive_access_token,
            )
        )
    else:
        logger.info("Google Drive not configured; loading local resume from '%s'.", resume_dir)
        docs = load_local_resumes(resume_dir)
        if not docs:
            result.errors.append(
                "No resume source configured: set GDRIVE_SERVICE_ACCOUNT_JSON and "
                "GDRIVE_RESUME_FILE_ID (or place a local resume in profile/resume/)."
            )
            return result

    result.scanned = len(docs)
    active_ids: set[str] = set()

    for doc_id, source_name, text, meta in docs:
        active_ids.add(doc_id)
        if not text:
            result.errors.append(f"Empty content extracted for resume '{source_name}'.")
            continue
        content_hash = sha256_text(text)
        if not rebuild and store.get_document_hash(NAMESPACE_RESUME, doc_id) == content_hash:
            result.skipped_unchanged += 1
            continue

        chunks = chunk_document(
            doc_id=doc_id,
            source_type="resume",
            source_name=source_name,
            text=text,
            content_hash=content_hash,
            metadata=meta,
        )
        vectors = embedder.embed_documents(
            [c.content for c in chunks],
            titles=[f"{c.source_name} - {c.section_title}" for c in chunks],
        )
        upserted = store.upsert_document(NAMESPACE_RESUME, doc_id, chunks, vectors)
        result.indexed += 1
        result.chunks_upserted += upserted

    if active_ids:
        existing_ids = store.list_doc_ids(NAMESPACE_RESUME)
        for stale_id in existing_ids - active_ids:
            store.delete_document(NAMESPACE_RESUME, stale_id)
            result.deleted += 1

    return result
