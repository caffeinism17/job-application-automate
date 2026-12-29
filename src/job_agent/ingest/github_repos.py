from __future__ import annotations

import base64
import logging
from typing import Any

import httpx

from job_agent.config import GitHubShowcaseConfig
from job_agent.models import IngestResult
from job_agent.rag.chunker import chunk_document, sha256_text
from job_agent.rag.embeddings import EmbeddingProvider
from job_agent.rag.store_base import NAMESPACE_GITHUB, VectorStore

logger = logging.getLogger(__name__)

_GITHUB_API = "https://api.github.com"
_MANIFEST_FILES = ("pyproject.toml", "package.json", "go.mod", "Cargo.toml", "Dockerfile")
_MAX_MANIFEST_CHARS = 4000
_MAX_README_CHARS = 18000


def _repo_doc_id(full_name: str) -> str:
    return f"repo:{full_name.lower()}"


def _repo_fingerprint(repo: dict[str, Any]) -> str:
    raw = "|".join(
        [
            str(repo.get("full_name", "")),
            str(repo.get("pushed_at", "")),
            str(repo.get("default_branch", "")),
            str(repo.get("description") or ""),
            ",".join(sorted(repo.get("topics") or [])),
            str(repo.get("language") or ""),
        ]
    )
    return sha256_text(raw)


class GitHubRepoIngester:
    """Ingests all non-fork public GitHub repositories for a user into the vector store."""

    def __init__(
        self,
        username: str,
        config: GitHubShowcaseConfig,
        github_token: str = "",
        client: httpx.Client | None = None,
    ) -> None:
        self.username = username.strip()
        self.config = config
        self.github_token = github_token.strip()
        self._external_client = client

    def _headers(self) -> dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "job-agent/0.1.0",
        }
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"
        return headers

    def _list_public_repos(self, client: httpx.Client) -> list[dict[str, Any]]:
        repos: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        exclude = {r.lower() for r in self.config.exclude_repos}

        # Include explicitly requested repos first.
        for full_name in self.config.include_repos:
            if full_name.lower() in exclude:
                continue
            resp = client.get(f"{_GITHUB_API}/repos/{full_name}", headers=self._headers())
            if resp.status_code == 200:
                repo = resp.json()
                key = str(repo.get("full_name", "")).lower()
                if key and key not in seen_names:
                    repos.append(repo)
                    seen_names.add(key)
            else:
                logger.warning(
                    "Could not fetch include_repo '%s': HTTP %d", full_name, resp.status_code
                )

        if not self.username:
            return repos[: self.config.max_repos]

        page = 1
        while True:
            resp = client.get(
                f"{_GITHUB_API}/users/{self.username}/repos",
                params={"type": "owner", "sort": "pushed", "per_page": 100, "page": page},
                headers=self._headers(),
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            for repo in batch:
                full_name = str(repo.get("full_name", ""))
                key = full_name.lower()
                if not key or key in seen_names or key in exclude:
                    continue
                if repo.get("private"):
                    continue
                if repo.get("fork") and not self.config.include_forks:
                    continue
                if repo.get("archived") and not self.config.include_archived:
                    continue
                repos.append(repo)
                seen_names.add(key)
            if len(batch) < 100:
                break
            page += 1

        repos.sort(key=lambda r: str(r.get("pushed_at", "")), reverse=True)
        return repos[: self.config.max_repos]

    def _fetch_languages(self, client: httpx.Client, full_name: str) -> list[str]:
        resp = client.get(f"{_GITHUB_API}/repos/{full_name}/languages", headers=self._headers())
        if resp.status_code != 200:
            return []
        data = resp.json()
        if not isinstance(data, dict):
            return []
        return [k for k, _ in sorted(data.items(), key=lambda kv: kv[1], reverse=True)]

    def _fetch_readme(self, client: httpx.Client, full_name: str) -> str:
        resp = client.get(f"{_GITHUB_API}/repos/{full_name}/readme", headers=self._headers())
        if resp.status_code != 200:
            return ""
        payload = resp.json()
        encoded = payload.get("content", "")
        if not encoded:
            return ""
        try:
            decoded = base64.b64decode(encoded).decode("utf-8", errors="replace")
            return decoded[:_MAX_README_CHARS]
        except Exception:
            return ""

    def _fetch_top_level_and_manifests(
        self, client: httpx.Client, full_name: str
    ) -> tuple[list[str], dict[str, str]]:
        resp = client.get(f"{_GITHUB_API}/repos/{full_name}/contents", headers=self._headers())
        if resp.status_code != 200:
            return [], {}
        items = resp.json()
        if not isinstance(items, list):
            return [], {}

        names: list[str] = []
        manifests: dict[str, str] = {}
        for item in items:
            name = str(item.get("name", ""))
            kind = str(item.get("type", ""))
            if name:
                names.append(f"{name}/" if kind == "dir" else name)
            if name in _MANIFEST_FILES and kind == "file":
                m_resp = client.get(
                    f"{_GITHUB_API}/repos/{full_name}/contents/{name}",
                    headers=self._headers(),
                )
                if m_resp.status_code == 200:
                    encoded = m_resp.json().get("content", "")
                    if encoded:
                        try:
                            text = base64.b64decode(encoded).decode("utf-8", errors="replace")
                            manifests[name] = text[:_MAX_MANIFEST_CHARS]
                        except Exception:
                            pass
        return names, manifests

    @staticmethod
    def _build_repo_markdown(
        repo: dict[str, Any],
        languages: list[str],
        readme: str,
        top_level: list[str],
        manifests: dict[str, str],
    ) -> str:
        full_name = str(repo.get("full_name", ""))
        desc = str(repo.get("description") or "No description provided.")
        url = str(repo.get("html_url", ""))
        homepage = str(repo.get("homepage") or "")
        topics = repo.get("topics") or []
        stars = int(repo.get("stargazers_count") or 0)

        parts = [
            f"## Project Overview\nRepository: {full_name}\nURL: {url}\nDescription: {desc}",
        ]
        if homepage:
            parts.append(f"Live Demo / Homepage: {homepage}")
        if languages:
            parts.append(f"Languages: {', '.join(languages)}")
        if topics:
            parts.append(f"Topics: {', '.join(topics)}")
        parts.append(f"Stars: {stars} | Last Pushed: {repo.get('pushed_at', '')}")

        if top_level:
            parts.append("## Repository Structure\n" + ", ".join(top_level[:50]))

        if manifests:
            manifest_blocks = [f"### {name}\n```\n{body}\n```" for name, body in manifests.items()]
            parts.append("## Key Configuration & Dependencies\n" + "\n\n".join(manifest_blocks))

        if readme.strip():
            parts.append("## README\n" + readme.strip())

        return "\n\n".join(parts)

    def ingest(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        *,
        rebuild: bool = False,
    ) -> IngestResult:
        result = IngestResult(namespace=NAMESPACE_GITHUB)
        if not self.username and not self.config.include_repos:
            result.errors.append(
                "No GitHub username configured; set GITHUB_USERNAME or github_showcase.username."
            )
            return result

        own_client = self._external_client is None
        client = self._external_client or httpx.Client(timeout=30.0)
        try:
            repos = self._list_public_repos(client)
            result.scanned = len(repos)
            active_doc_ids: set[str] = set()

            for repo in repos:
                full_name = str(repo.get("full_name", ""))
                doc_id = _repo_doc_id(full_name)
                active_doc_ids.add(doc_id)
                fingerprint = _repo_fingerprint(repo)

                if not rebuild and store.get_document_hash(NAMESPACE_GITHUB, doc_id) == fingerprint:
                    result.skipped_unchanged += 1
                    continue

                try:
                    languages = self._fetch_languages(client, full_name)
                    readme = self._fetch_readme(client, full_name)
                    top_level, manifests = self._fetch_top_level_and_manifests(client, full_name)
                    doc_text = self._build_repo_markdown(
                        repo, languages, readme, top_level, manifests
                    )
                    meta = {
                        "origin": "github_public",
                        "repo_name": full_name,
                        "repo_url": str(repo.get("html_url", "")),
                        "homepage": str(repo.get("homepage") or ""),
                        "primary_language": str(repo.get("language") or ""),
                        "languages": languages[:8],
                        "topics": list(repo.get("topics") or [])[:12],
                        "stars": int(repo.get("stargazers_count") or 0),
                    }
                    chunks = chunk_document(
                        doc_id=doc_id,
                        source_type="github_repo",
                        source_name=full_name,
                        text=doc_text,
                        content_hash=fingerprint,
                        metadata=meta,
                    )
                    vectors = embedder.embed_documents(
                        [c.content for c in chunks],
                        titles=[f"{c.source_name} - {c.section_title}" for c in chunks],
                    )
                    upserted = store.upsert_document(NAMESPACE_GITHUB, doc_id, chunks, vectors)
                    result.indexed += 1
                    result.chunks_upserted += upserted
                except Exception as exc:
                    msg = f"Failed to ingest repo '{full_name}': {exc}"
                    logger.warning(msg)
                    result.errors.append(msg)

            existing_doc_ids = store.list_doc_ids(NAMESPACE_GITHUB)
            for stale_id in existing_doc_ids - active_doc_ids:
                store.delete_document(NAMESPACE_GITHUB, stale_id)
                result.deleted += 1

            return result
        finally:
            if own_client:
                client.close()
