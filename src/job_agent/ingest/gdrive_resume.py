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
_GOOGLE_FOLDER_MIME = "application/vnd.google-apps.folder"
_GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
_GOOGLE_SLIDES_MIME = "application/vnd.google-apps.presentation"
_SUPPORTED_FILE_MIMES = frozenset(
    {
        _GOOGLE_DOC_MIME,
        _GOOGLE_SLIDES_MIME,
        "application/pdf",
        "text/markdown",
        "text/plain",
        "text/x-markdown",
    }
)
_SUPPORTED_EXTENSIONS = frozenset({".pdf", ".md", ".txt"})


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


def _infer_doc_category(file_name: str, folder_path: str = "") -> str:
    combined = f"{folder_path}/{file_name}".lower()
    if "resume" in combined or "cv" in combined:
        return "resume"
    if "cover" in combined:
        return "cover_letter"
    if "portfolio" in combined or "project" in combined or "case" in combined:
        return "portfolio"
    return "personal_doc"


def _gdrive_file_fingerprint(meta: dict[str, Any]) -> str | None:
    modified = str(meta.get("modifiedTime") or "")
    checksum = str(meta.get("md5Checksum") or "")
    if not modified and not checksum:
        return None
    raw = f"{meta.get('id', '')}|{meta.get('name', '')}|{modified}|{checksum}"
    return sha256_text(raw)


def _is_supported_gdrive_file(meta: dict[str, Any]) -> bool:
    mime = str(meta.get("mimeType") or "")
    if mime in _SUPPORTED_FILE_MIMES:
        return True
    name = str(meta.get("name") or "").lower()
    return any(name.endswith(ext) for ext in _SUPPORTED_EXTENSIONS)


def _build_gdrive_access_token(service_account_json: str) -> str:
    info = json.loads(service_account_json)
    creds = service_account.Credentials.from_service_account_info(info, scopes=_DRIVE_SCOPES)
    creds.refresh(Request())
    if not creds.token:
        raise RuntimeError("Failed to obtain Google Drive OAuth access token from service account.")
    return str(creds.token)


def list_gdrive_folder_files(
    *,
    folder_id: str,
    client: httpx.Client,
    headers: dict[str, str],
    max_depth: int = 3,
) -> list[dict[str, Any]]:
    """Recursively list supported documents inside a Google Drive folder."""
    files: list[dict[str, Any]] = []
    visited_folders: set[str] = set()

    def _walk(current_folder_id: str, rel_path: str, depth: int) -> None:
        if current_folder_id in visited_folders or depth > max_depth:
            return
        visited_folders.add(current_folder_id)

        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "q": f"'{current_folder_id}' in parents and trashed = false",
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,md5Checksum)",
                "pageSize": 100,
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
            }
            if page_token:
                params["pageToken"] = page_token

            resp = client.get(f"{_DRIVE_API_BASE}/files", params=params, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

            for item in payload.get("files") or []:
                item_id = str(item.get("id") or "").strip()
                item_name = str(item.get("name") or "").strip()
                mime = str(item.get("mimeType") or "")
                if not item_id:
                    continue
                if mime == _GOOGLE_FOLDER_MIME:
                    child_path = f"{rel_path}/{item_name}".strip("/") if item_name else rel_path
                    _walk(item_id, child_path, depth + 1)
                elif _is_supported_gdrive_file(item):
                    enriched = dict(item)
                    enriched["folder_path"] = rel_path
                    files.append(enriched)
                else:
                    logger.info(
                        "Skipping unsupported Drive file '%s' (mimeType=%s).", item_name, mime
                    )

            page_token = payload.get("nextPageToken")
            if not page_token:
                break

    _walk(folder_id.strip(), "", 0)
    return files


def _download_gdrive_file_text(
    file_meta: dict[str, Any],
    client: httpx.Client,
    headers: dict[str, str],
) -> str:
    file_id = str(file_meta["id"])
    name = str(file_meta.get("name", f"doc-{file_id}"))
    mime = str(file_meta.get("mimeType", ""))

    if mime == _GOOGLE_DOC_MIME:
        export_resp = client.get(
            f"{_DRIVE_API_BASE}/files/{file_id}/export",
            params={"mimeType": "text/markdown"},
            headers=headers,
        )
        if export_resp.status_code in {400, 415}:
            export_resp = client.get(
                f"{_DRIVE_API_BASE}/files/{file_id}/export",
                params={"mimeType": "text/plain"},
                headers=headers,
            )
        export_resp.raise_for_status()
        return export_resp.text.strip()

    if mime == _GOOGLE_SLIDES_MIME:
        export_resp = client.get(
            f"{_DRIVE_API_BASE}/files/{file_id}/export",
            params={"mimeType": "text/plain"},
            headers=headers,
        )
        export_resp.raise_for_status()
        return export_resp.text.strip()

    dl_resp = client.get(
        f"{_DRIVE_API_BASE}/files/{file_id}",
        params={"alt": "media"},
        headers=headers,
    )
    dl_resp.raise_for_status()
    if mime == "application/pdf" or name.lower().endswith(".pdf"):
        return extract_pdf_text(dl_resp.content).strip()
    return dl_resp.content.decode("utf-8", errors="replace").strip()


def fetch_gdrive_resume(
    *,
    service_account_json: str,
    file_id: str,
    client: httpx.Client | None = None,
    access_token: str | None = None,
) -> tuple[str, str, str, dict[str, Any]]:
    """Fetch a single document (Google Doc, Slides, PDF, MD, or TXT) from Google Drive via REST v3."""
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
        meta.setdefault("id", file_id)
        name = str(meta.get("name", f"resume-{file_id}"))
        text = _download_gdrive_file_text(meta, http, headers)

        doc_id = f"gdrive:{file_id}"
        doc_meta = {
            "origin": "google_drive",
            "file_id": file_id,
            "file_name": name,
            "folder_path": "",
            "doc_category": _infer_doc_category(name),
            "mime_type": str(meta.get("mimeType", "")),
            "modified_time": str(meta.get("modifiedTime", "")),
        }
        return doc_id, name, text, doc_meta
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
        if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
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
                {
                    "origin": "local",
                    "file_name": path.name,
                    "doc_category": _infer_doc_category(path.name),
                },
            )
        )
    return docs


def _ingest_gdrive_documents(
    *,
    store: VectorStore,
    embedder: EmbeddingProvider,
    service_account_json: str,
    folder_id: str,
    file_id: str,
    rebuild: bool,
    http_client: httpx.Client | None,
    access_token: str | None,
) -> IngestResult:
    result = IngestResult(namespace=NAMESPACE_RESUME)
    token = access_token or _build_gdrive_access_token(service_account_json)
    headers = {"Authorization": f"Bearer {token}"}
    own_client = http_client is None
    client = http_client or httpx.Client(timeout=30.0)

    try:
        if folder_id.strip():
            logger.info("Listing Google Drive folder '%s'...", folder_id.strip())
            file_metas = list_gdrive_folder_files(
                folder_id=folder_id.strip(),
                client=client,
                headers=headers,
            )
        else:
            target_id = file_id.strip()
            meta_resp = client.get(
                f"{_DRIVE_API_BASE}/files/{target_id}",
                params={"fields": "id,name,mimeType,modifiedTime,md5Checksum"},
                headers=headers,
            )
            meta_resp.raise_for_status()
            meta = meta_resp.json()
            meta.setdefault("id", target_id)
            if str(meta.get("mimeType") or "") == _GOOGLE_FOLDER_MIME:
                logger.info(
                    "ID '%s' is a Google Drive folder; listing all supported files recursively.",
                    target_id,
                )
                file_metas = list_gdrive_folder_files(
                    folder_id=target_id,
                    client=client,
                    headers=headers,
                )
            else:
                meta["folder_path"] = ""
                file_metas = [meta]

        result.scanned = len(file_metas)
        active_ids: set[str] = set()

        for file_meta in file_metas:
            fid = str(file_meta["id"])
            file_name = str(file_meta.get("name", f"doc-{fid}"))
            folder_path = str(file_meta.get("folder_path", ""))
            display_name = f"{folder_path}/{file_name}" if folder_path else file_name
            doc_id = f"gdrive:{fid}"
            active_ids.add(doc_id)

            pre_hash = _gdrive_file_fingerprint(file_meta)
            if (
                not rebuild
                and pre_hash is not None
                and store.get_document_hash(NAMESPACE_RESUME, doc_id) == pre_hash
            ):
                result.skipped_unchanged += 1
                continue

            try:
                text = _download_gdrive_file_text(file_meta, client, headers)
            except Exception as exc:
                msg = f"Failed to download Drive file '{display_name}': {exc}"
                logger.warning(msg)
                result.errors.append(msg)
                continue

            if not text:
                result.errors.append(f"Empty content extracted for Drive file '{display_name}'.")
                continue

            content_hash = pre_hash or sha256_text(text)
            if not rebuild and store.get_document_hash(NAMESPACE_RESUME, doc_id) == content_hash:
                result.skipped_unchanged += 1
                continue

            doc_meta = {
                "origin": "google_drive",
                "file_id": fid,
                "file_name": file_name,
                "folder_path": folder_path,
                "doc_category": _infer_doc_category(file_name, folder_path),
                "mime_type": str(file_meta.get("mimeType", "")),
                "modified_time": str(file_meta.get("modifiedTime", "")),
            }
            chunks = chunk_document(
                doc_id=doc_id,
                source_type="resume",
                source_name=display_name,
                text=text,
                content_hash=content_hash,
                metadata=doc_meta,
            )
            vectors = embedder.embed_documents(
                [c.content for c in chunks],
                titles=[f"{c.source_name} - {c.section_title}" for c in chunks],
            )
            upserted = store.upsert_document(NAMESPACE_RESUME, doc_id, chunks, vectors)
            result.indexed += 1
            result.chunks_upserted += upserted

        # Listing succeeded; prune documents that were removed from the Drive folder.
        existing_ids = store.list_doc_ids(NAMESPACE_RESUME)
        for stale_id in existing_ids - active_ids:
            store.delete_document(NAMESPACE_RESUME, stale_id)
            result.deleted += 1

        return result
    finally:
        if own_client:
            client.close()


def ingest_resume(
    *,
    store: VectorStore,
    embedder: EmbeddingProvider,
    resume_dir: Path,
    gdrive_service_account_json: str = "",
    gdrive_folder_id: str = "",
    gdrive_resume_file_id: str = "",
    rebuild: bool = False,
    http_client: httpx.Client | None = None,
    gdrive_access_token: str | None = None,
) -> IngestResult:
    """Incrementally ingest personal docs from a Google Drive folder (preferred), single Drive file, or local dir."""
    if gdrive_service_account_json.strip() and (
        gdrive_folder_id.strip() or gdrive_resume_file_id.strip()
    ):
        return _ingest_gdrive_documents(
            store=store,
            embedder=embedder,
            service_account_json=gdrive_service_account_json,
            folder_id=gdrive_folder_id,
            file_id=gdrive_resume_file_id,
            rebuild=rebuild,
            http_client=http_client,
            access_token=gdrive_access_token,
        )

    result = IngestResult(namespace=NAMESPACE_RESUME)
    logger.info("Google Drive not configured; loading local documents from '%s'.", resume_dir)
    docs = load_local_resumes(resume_dir)
    if not docs:
        result.errors.append(
            "No resume source configured: set GDRIVE_SERVICE_ACCOUNT_JSON and "
            "GDRIVE_FOLDER_ID (or GDRIVE_RESUME_FILE_ID, or place local docs in profile/resume/)."
        )
        return result

    result.scanned = len(docs)
    active_ids: set[str] = set()

    for doc_id, source_name, text, meta in docs:
        active_ids.add(doc_id)
        if not text:
            result.errors.append(f"Empty content extracted for '{source_name}'.")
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
