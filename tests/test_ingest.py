from __future__ import annotations

import base64
from urllib.parse import urlencode

from job_agent.config import GitHubShowcaseConfig
from job_agent.ingest import gdrive_resume
from job_agent.ingest.gdrive_resume import fetch_gdrive_resume, ingest_resume
from job_agent.ingest.github_repos import GitHubRepoIngester
from job_agent.rag.sqlite_store import SQLiteVectorStore
from job_agent.rag.store_base import NAMESPACE_GITHUB, NAMESPACE_RESUME
from tests.test_rag_and_stores import FakeEmbedder

_DRIVE_FIELDS = "nextPageToken,files(id,name,mimeType,modifiedTime,md5Checksum)"


def _drive_list_url(folder_id: str) -> str:
    params = urlencode(
        {
            "q": f"'{folder_id}' in parents and trashed = false",
            "fields": _DRIVE_FIELDS,
            "pageSize": 100,
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
    )
    return f"https://www.googleapis.com/drive/v3/files?{params}"


def test_gdrive_google_doc_export_markdown_and_plain_fallback(httpx_mock) -> None:
    file_id = "doc123"
    httpx_mock.add_response(
        url=f"https://www.googleapis.com/drive/v3/files/{file_id}?fields=id%2Cname%2CmimeType%2CmodifiedTime%2Cmd5Checksum",
        json={
            "id": file_id,
            "name": "My SG Resume",
            "mimeType": "application/vnd.google-apps.document",
            "modifiedTime": "2026-12-01T00:00:00Z",
        },
    )
    # Simulate markdown export returning 400 -> fallback to text/plain.
    httpx_mock.add_response(
        url=f"https://www.googleapis.com/drive/v3/files/{file_id}/export?mimeType=text%2Fmarkdown",
        status_code=400,
    )
    httpx_mock.add_response(
        url=f"https://www.googleapis.com/drive/v3/files/{file_id}/export?mimeType=text%2Fplain",
        text="EXPERIENCE\nBuilt Python FastAPI RAG systems in Singapore.",
    )

    doc_id, name, text, meta = fetch_gdrive_resume(
        service_account_json="{}",
        file_id=file_id,
        access_token="fake-token",
    )
    assert doc_id == "gdrive:doc123"
    assert name == "My SG Resume"
    assert "FastAPI RAG" in text
    assert meta["origin"] == "google_drive"
    assert meta["doc_category"] == "resume"


def test_gdrive_resume_incremental_sync_skips_unchanged(tmp_path, httpx_mock) -> None:
    file_id = "md456"
    # Metadata fetched on both runs; ?alt=media only downloaded on the first run!
    for _ in range(2):
        httpx_mock.add_response(
            url=f"https://www.googleapis.com/drive/v3/files/{file_id}?fields=id%2Cname%2CmimeType%2CmodifiedTime%2Cmd5Checksum",
            json={
                "id": file_id,
                "name": "resume.md",
                "mimeType": "text/markdown",
                "modifiedTime": "2026-12-01T00:00:00Z",
            },
        )
    httpx_mock.add_response(
        url=f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media",
        text="# Summary\nAI Application Engineer in Singapore using Gemini and Pinecone.",
    )

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()

    res1 = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_resume_file_id=file_id,
        gdrive_access_token="fake-token",
    )
    assert res1.indexed == 1
    assert res1.skipped_unchanged == 0

    res2 = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_resume_file_id=file_id,
        gdrive_access_token="fake-token",
    )
    assert res2.indexed == 0
    assert res2.skipped_unchanged == 1
    assert store.get_stats().namespaces[NAMESPACE_RESUME] >= 1
    store.close()


def test_gdrive_folder_recursive_ingest_incremental_and_prune(
    tmp_path, httpx_mock, monkeypatch
) -> None:
    monkeypatch.setattr(
        gdrive_resume,
        "extract_pdf_text",
        lambda _raw: "AI Projects Portfolio: Built hybrid RAG engine with Pinecone and Gemini.",
    )

    root_id = "folder-root"
    sub_id = "folder-portfolio"

    # Run 1: Root has Resume (Google Doc), Cover_Letter.md, headshot.png (ignored), and subfolder Portfolio/.
    httpx_mock.add_response(
        url=_drive_list_url(root_id),
        json={
            "files": [
                {
                    "id": "res-1",
                    "name": "Software_Resume",
                    "mimeType": "application/vnd.google-apps.document",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": "cov-1",
                    "name": "Cover_Letter.md",
                    "mimeType": "text/markdown",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": "img-1",
                    "name": "headshot.png",
                    "mimeType": "image/png",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": sub_id,
                    "name": "Portfolio",
                    "mimeType": "application/vnd.google-apps.folder",
                },
            ]
        },
    )
    httpx_mock.add_response(
        url=_drive_list_url(sub_id),
        json={
            "files": [
                {
                    "id": "port-1",
                    "name": "AI_Projects.pdf",
                    "mimeType": "application/pdf",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                    "md5Checksum": "abc123",
                }
            ]
        },
    )
    httpx_mock.add_response(
        url="https://www.googleapis.com/drive/v3/files/res-1/export?mimeType=text%2Fmarkdown",
        text="# Experience\nPython FastAPI Engineer.",
    )
    httpx_mock.add_response(
        url="https://www.googleapis.com/drive/v3/files/cov-1?alt=media",
        text="Passionate about building LLM applications.",
    )
    httpx_mock.add_response(
        url="https://www.googleapis.com/drive/v3/files/port-1?alt=media",
        content=b"%PDF-fake-bytes",
    )

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()

    res1 = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_folder_id=root_id,
        gdrive_access_token="fake-token",
    )
    assert res1.scanned == 3
    assert res1.indexed == 3
    assert res1.skipped_unchanged == 0
    assert res1.errors == []
    assert store.list_doc_ids(NAMESPACE_RESUME) == {
        "gdrive:res-1",
        "gdrive:cov-1",
        "gdrive:port-1",
    }

    # Verify doc_category & folder_path metadata were stored on chunks.
    hits = store.query_dense(
        NAMESPACE_RESUME, embedder.embed_query("pinecone rag gemini"), top_k=10
    )
    by_doc = {c.doc_id: c for c, _ in hits}
    assert by_doc["gdrive:res-1"].metadata["doc_category"] == "resume"
    assert by_doc["gdrive:cov-1"].metadata["doc_category"] == "cover_letter"
    assert by_doc["gdrive:port-1"].metadata["doc_category"] == "portfolio"
    assert by_doc["gdrive:port-1"].metadata["folder_path"] == "Portfolio"

    # Run 2: Same modifiedTime -> skips all 3 without downloading content.
    httpx_mock.add_response(
        url=_drive_list_url(root_id),
        json={
            "files": [
                {
                    "id": "res-1",
                    "name": "Software_Resume",
                    "mimeType": "application/vnd.google-apps.document",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": "cov-1",
                    "name": "Cover_Letter.md",
                    "mimeType": "text/markdown",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": sub_id,
                    "name": "Portfolio",
                    "mimeType": "application/vnd.google-apps.folder",
                },
            ]
        },
    )
    httpx_mock.add_response(
        url=_drive_list_url(sub_id),
        json={
            "files": [
                {
                    "id": "port-1",
                    "name": "AI_Projects.pdf",
                    "mimeType": "application/pdf",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                    "md5Checksum": "abc123",
                }
            ]
        },
    )
    res2 = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_folder_id=root_id,
        gdrive_access_token="fake-token",
    )
    assert res2.indexed == 0
    assert res2.skipped_unchanged == 3

    # Run 3: Cover letter updated, portfolio removed -> re-index 1, skip 1, delete 1.
    httpx_mock.add_response(
        url=_drive_list_url(root_id),
        json={
            "files": [
                {
                    "id": "res-1",
                    "name": "Software_Resume",
                    "mimeType": "application/vnd.google-apps.document",
                    "modifiedTime": "2026-12-01T00:00:00Z",
                },
                {
                    "id": "cov-1",
                    "name": "Cover_Letter.md",
                    "mimeType": "text/markdown",
                    "modifiedTime": "2026-12-29T10:00:00Z",
                },
            ]
        },
    )
    httpx_mock.add_response(
        url="https://www.googleapis.com/drive/v3/files/cov-1?alt=media",
        text="Updated cover letter emphasizing FastAPI & Pinecone.",
    )
    res3 = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_folder_id=root_id,
        gdrive_access_token="fake-token",
    )
    assert res3.indexed == 1
    assert res3.skipped_unchanged == 1
    assert res3.deleted == 1
    assert store.list_doc_ids(NAMESPACE_RESUME) == {"gdrive:res-1", "gdrive:cov-1"}
    store.close()


def test_gdrive_folder_id_in_resume_file_id_autodetects_folder(tmp_path, httpx_mock) -> None:
    folder_id = "auto-folder"
    httpx_mock.add_response(
        url=f"https://www.googleapis.com/drive/v3/files/{folder_id}?fields=id%2Cname%2CmimeType%2CmodifiedTime%2Cmd5Checksum",
        json={
            "id": folder_id,
            "name": "Career Docs",
            "mimeType": "application/vnd.google-apps.folder",
        },
    )
    httpx_mock.add_response(
        url=_drive_list_url(folder_id),
        json={
            "files": [
                {
                    "id": "slides-1",
                    "name": "Project_Deck",
                    "mimeType": "application/vnd.google-apps.presentation",
                    "modifiedTime": "2026-12-10T00:00:00Z",
                }
            ]
        },
    )
    httpx_mock.add_response(
        url="https://www.googleapis.com/drive/v3/files/slides-1/export?mimeType=text%2Fplain",
        text="Project Deck: RAG Copilot Architecture.",
    )

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()
    res = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path,
        gdrive_service_account_json='{"type":"service_account"}',
        gdrive_resume_file_id=folder_id,
        gdrive_access_token="fake-token",
    )
    assert res.scanned == 1
    assert res.indexed == 1
    assert store.list_doc_ids(NAMESPACE_RESUME) == {"gdrive:slides-1"}
    store.close()


def test_github_repo_ingester_filters_forks_skips_unchanged_and_prunes(
    tmp_path, httpx_mock
) -> None:
    readme_b64 = base64.b64encode(b"# SG RAG Agent\nPython FastAPI Pinecone Gemini").decode()
    pyproject_b64 = base64.b64encode(b'[project]\nname = "sg-rag-agent"').decode()

    repo_list_url = (
        "https://api.github.com/users/alice/repos?type=owner&sort=pushed&per_page=100&page=1"
    )
    httpx_mock.add_response(
        url=repo_list_url,
        json=[
            {
                "full_name": "alice/sg-rag-agent",
                "html_url": "https://github.com/alice/sg-rag-agent",
                "description": "AI job agent in Singapore",
                "pushed_at": "2026-12-20T00:00:00Z",
                "default_branch": "main",
                "language": "Python",
                "topics": ["rag", "llm"],
                "stargazers_count": 12,
                "fork": False,
                "archived": False,
                "private": False,
            },
            {
                "full_name": "alice/forked-lib",
                "fork": True,
                "archived": False,
                "private": False,
            },
            {
                "full_name": "alice/old-archived",
                "fork": False,
                "archived": True,
                "private": False,
            },
        ],
    )
    httpx_mock.add_response(
        url="https://api.github.com/repos/alice/sg-rag-agent/languages",
        json={"Python": 12000, "Dockerfile": 400},
    )
    httpx_mock.add_response(
        url="https://api.github.com/repos/alice/sg-rag-agent/readme",
        json={"content": readme_b64},
    )
    httpx_mock.add_response(
        url="https://api.github.com/repos/alice/sg-rag-agent/contents",
        json=[
            {"name": "src", "type": "dir"},
            {"name": "pyproject.toml", "type": "file"},
        ],
    )
    httpx_mock.add_response(
        url="https://api.github.com/repos/alice/sg-rag-agent/contents/pyproject.toml",
        json={"content": pyproject_b64},
    )

    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()
    ingester = GitHubRepoIngester(username="alice", config=GitHubShowcaseConfig())

    res1 = ingester.ingest(store, embedder)
    assert res1.scanned == 1
    assert res1.indexed == 1
    assert res1.errors == []
    assert store.list_doc_ids(NAMESPACE_GITHUB) == {"repo:alice/sg-rag-agent"}

    # Second run with same repo snapshot skips fetching README/manifests entirely.
    httpx_mock.add_response(
        url=repo_list_url,
        json=[
            {
                "full_name": "alice/sg-rag-agent",
                "html_url": "https://github.com/alice/sg-rag-agent",
                "description": "AI job agent in Singapore",
                "pushed_at": "2026-12-20T00:00:00Z",
                "default_branch": "main",
                "language": "Python",
                "topics": ["rag", "llm"],
                "stargazers_count": 12,
                "fork": False,
                "archived": False,
                "private": False,
            }
        ],
    )
    res2 = ingester.ingest(store, embedder)
    assert res2.indexed == 0
    assert res2.skipped_unchanged == 1

    # Third run where repo was deleted prunes stale vectors.
    httpx_mock.add_response(url=repo_list_url, json=[])
    res3 = ingester.ingest(store, embedder)
    assert res3.deleted == 1
    assert store.list_doc_ids(NAMESPACE_GITHUB) == set()
    store.close()


def test_ingest_resume_reports_error_when_no_source_configured(tmp_path) -> None:
    store = SQLiteVectorStore(tmp_path / "state.db")
    embedder = FakeEmbedder()

    res = ingest_resume(
        store=store,
        embedder=embedder,
        resume_dir=tmp_path / "missing_resume_dir",
    )
    assert res.scanned == 0
    assert res.indexed == 0
    assert len(res.errors) == 1
    assert "GDRIVE_SERVICE_ACCOUNT_JSON" in res.errors[0]
    assert "GDRIVE_FOLDER_ID" in res.errors[0]
    store.close()
