from __future__ import annotations

import base64

from job_agent.config import GitHubShowcaseConfig
from job_agent.ingest.gdrive_resume import fetch_gdrive_resume, ingest_resume
from job_agent.ingest.github_repos import GitHubRepoIngester
from job_agent.rag.sqlite_store import SQLiteVectorStore
from job_agent.rag.store_base import NAMESPACE_GITHUB, NAMESPACE_RESUME
from tests.test_rag_and_stores import FakeEmbedder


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


def test_gdrive_resume_incremental_sync_skips_unchanged(tmp_path, httpx_mock) -> None:
    file_id = "md456"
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
    store.close()
