# Singapore AI Job Application Agent (`job-agent`)

An autonomous, zero-infrastructure **AI Agent & Hybrid RAG** automation pipeline built for **Singapore Software Engineer, AI Application Engineer, and related roles**—powered by **Google Gemini**, **Pinecone Serverless (Free Tier)**, **Google Drive**, **GitHub REST API**, and **GitHub Actions**.

This repository is designed to be **public-portfolio-safe**: personal resumes are never committed to Git, RAG ingestion runs in its own dedicated workflow directly from Google Drive and your public GitHub repositories, and all published job packets pass through a PII scrubber.

---

## Architecture & Workflows

```mermaid
flowchart TD
    subgraph WF1["Workflow 1: Vector DB Manager (manage_vector_db.yml)"]
        T1["Schedule: Sun 08:00 SGT / Manual Dispatch"]
        Action{"Action"}
        GD["Google Drive Folder (Resume / Cover / Portfolio)"]
        GH["All Public GitHub Repos (GitHub API)"]
        Chunk["Chunk + SHA-256 Incremental Diff"]
        Emb1["Gemini Embeddings (gemini-embedding-001)"]
        Maint["Namespace Stats / Reset"]

        T1 --> Action
        Action -->|"sync / rebuild"| GD
        Action -->|"sync / rebuild"| GH
        GD --> Chunk
        GH --> Chunk
        Chunk --> Emb1
        Action -->|"stats / reset_seen_jobs"| Maint
    end

    subgraph PC["Pinecone Serverless Free Tier (aws / us-east-1)"]
        NS_R[("resume")]
        NS_G[("github_repos")]
        NS_S[("seen_jobs")]
    end

    Emb1 -->|"Upsert / Prefix-Delete"| NS_R
    Emb1 -->|"Upsert / Prefix-Delete"| NS_G
    Maint -->|"Read / Clear"| NS_S
    Maint -->|"Read Stats"| NS_R
    Maint -->|"Read Stats"| NS_G

    subgraph WF2["Workflow 2: Job Hunt (job_hunter.yml)"]
        T2["Schedule: Daily 08:30 SGT / Manual Dispatch"]
        ATS["ATS Boards (Greenhouse, Lever, Ashby)"]
        AGG["Aggregator APIs (Adzuna, JSearch)"]
        JS["JobSpy (LinkedIn / Indeed)"]
        S1["Stage 1: Hard Filters + Dedup + Work-Auth Flags"]
        S2["Stage 2: Hybrid RAG (Pinecone Top-K + BM25 RRF)"]
        S3["Stage 3: Gemini Evaluator (0-100 Score + Gaps)"]
        Gate{"Score >= 70? (Top 10 Cap)"}
        S4["Stage 4: Grounded PII-Safe Packet Generator"]
        Issues["Publish GitHub Issues + Step Summary"]
        SaveSeen["Record Processed Jobs"]

        T2 --> ATS
        T2 --> AGG
        T2 --> JS
        ATS --> S1
        AGG --> S1
        JS --> S1
        S1 --> S2
        S2 --> S3
        S3 --> Gate
        Gate -->|"Yes"| S4
        S4 --> Issues
        Issues --> SaveSeen
        Gate -->|"No"| SaveSeen
    end

    NS_S -.->|"Check Seen IDs"| S1
    NS_R -.->|"Query Top-K Resume"| S2
    NS_G -.->|"Query Top-K Repos"| S2
    SaveSeen -->|"Upsert Seen IDs"| NS_S
```

---

## Key Features

- **Separated Vector DB Lifecycle (`manage_vector_db.yml`)**
  - Pulls your **Google Drive folder** recursively (resume, cover letter, and project portfolio PDFs, Google Docs, Google Slides, MD/TXT) using a least-privilege **Service Account** (no expiring 7-day OAuth refresh tokens). Skips unsupported binary files and unchanged docs via metadata fingerprinting.
  - Paginates **all non-fork public GitHub repositories** via `GITHUB_TOKEN`, ingesting metadata, languages, topics, top-level tree, key manifests (`pyproject.toml`, `package.json`, `go.mod`, `Cargo.toml`, `Dockerfile`), and `README.md`.
  - Uses deterministic hierarchical IDs (`doc_id#chunk-0000`) and **SHA-256 / repo-snapshot fingerprinting** to skip unchanged docs and safely delete stale chunks on Pinecone Serverless (`index.list(prefix=...)` + `index.delete(ids=...)`).
  - Manual actions: `sync`, `rebuild`, `stats`, `reset_seen_jobs`.
- **Singapore-Focused Multi-Source Discovery (`job_hunter.yml`)**
  - **ATS Public JSON Boards** (**Greenhouse**, **Lever**, **Ashby**)
  - **Official Job Aggregator APIs** (**Adzuna API v1** & **JSearch via RapidAPI / Google for Jobs**) — free tiers, zero scraping blocks, automatically skipped when secrets are unset
  - **Best-effort JobSpy** (`indeed`, `linkedin`) isolated per site so datacenter rate-limits warn cleanly without breaking the pipeline
  - **MyCareersFuture** public JSON API (`/v2/jobs`) — disabled by default (`enabled: false`), optional for SC/PR applicants with Singpass
- **Hybrid RAG + Multi-Stage Grounded Gemini Agent**
  - Stage 1 (`$0` LLM): O(1) `seen_jobs` lookup + SG location, recency, title, company, and salary rules + **SG Work-Auth Flagger** (`SC/PR only`, `security clearance`, `no sponsorship`) configurable in `profile/preferences.yaml`.
  - Stage 2: Dense retrieval (`gemini-embedding-001`, 768-dim) from Pinecone `resume` + `github_repos` namespaces fused with pure-Python **BM25 via Reciprocal Rank Fusion (RRF)**.
  - Stage 3: Structured `gemini-3.5-flash-lite` evaluation (`0–100` score, subscores, matched skills, honest gaps, recommended repos).
  - Stage 4: Grounded application packet generator (cover letter, tailored resume summary & bullet tweaks, GitHub repo talking points, screening Q&A drafts) with citation tags and **PII scrubbing** before opening GitHub Issues.
- **Pluggable Vector Store**
  - Production: `VECTOR_BACKEND=pinecone` (Pinecone Free Starter Serverless, `aws/us-east-1`, 3 namespaces: `resume`, `github_repos`, `seen_jobs`).
  - Local dev & CI: `VECTOR_BACKEND=local` (zero-dependency SQLite + NumPy exact cosine similarity).

---

## Setup Guide

### 1. API Keys & Accounts (All Free Tier)

1. **Google Gemini API Key** — Create one in [Google AI Studio](https://aistudio.google.com/).
2. **Pinecone Free Starter Key** — Create a free account at [Pinecone](https://www.pinecone.io/). The app automatically creates a `768`-dim `cosine` serverless index in `aws/us-east-1` named `job-agent`.
3. **Google Drive Service Account** *(for automatic Google Drive folder sync)*:
   - In Google Cloud Console, enable the **Google Drive API**.
   - Create a **Service Account** → Keys → Add Key → **JSON**.
   - Put your resume, cover letter, and project portfolio PDFs inside one **Google Drive folder** (subfolders are supported).
   - Right-click the folder → **Share** → add the service account email as **Viewer**.
   - Copy the Folder ID from the URL: `https://drive.google.com/drive/folders/<FOLDER_ID>`.
4. **Optional Job Aggregator APIs** *(free tiers, no scraping/IP blocks)*:
   - **Adzuna API**: Register at [developer.adzuna.com](https://developer.adzuna.com/) and save `ADZUNA_APP_ID` + `ADZUNA_APP_KEY`.
   - **JSearch (Google for Jobs)**: Subscribe to the free Basic plan on [RapidAPI JSearch](https://rapidapi.com/letscrape-6bRBa3QguO5/api/jsearch) and save `RAPIDAPI_KEY`.

### 2. GitHub Repository Secrets & Variables

In **Settings → Secrets and variables → Actions**:

| Name | Type | Required | Purpose |
| :--- | :---: | :---: | :--- |
| `GEMINI_API_KEY` | Secret | Yes | Gemini LLM + `gemini-embedding-001` embeddings |
| `PINECONE_API_KEY` | Secret | Yes | Pinecone Serverless vector store |
| `GDRIVE_SERVICE_ACCOUNT_JSON` | Secret | For WF1 | Service Account JSON (read-only access to shared folder) |
| `GDRIVE_FOLDER_ID` | Secret | For WF1 | Google Drive folder ID (resume, cover letter, portfolio PDFs) |
| `GITHUB_USERNAME` | Variable | Optional | Defaults to repository owner |
| `PINECONE_INDEX_NAME` | Variable | Optional | Defaults to `job-agent` |
| `ADZUNA_APP_ID` | Secret | Optional | Adzuna Developer API App ID (auto-skipped if unset) |
| `ADZUNA_APP_KEY` | Secret | Optional | Adzuna Developer API App Key (auto-skipped if unset) |
| `RAPIDAPI_KEY` | Secret | Optional | RapidAPI key for JSearch / Google for Jobs (auto-skipped if unset) |
| `TARGET_ISSUES_REPO` | Variable | Optional | Defaults to this repo (Public Demo Mode); set to `owner/private-repo` to keep Issues private |
| `TARGET_ISSUES_TOKEN` | Secret | Optional | Fine-grained PAT with `Issues: Read & write` on `TARGET_ISSUES_REPO` |

### 3. Run the Workflows

1. Open **Actions → Vector DB Manager → Run workflow** with `action=sync` to ingest your Google Drive resume and all public GitHub repos into Pinecone.
2. Open **Actions → Job Hunt → Run workflow** with `dry_run=true` first to preview generated Markdown packets in the workflow artifacts.
3. Re-run with `dry_run=false` (or wait for the daily **08:30 SGT** schedule) to start receiving labeled GitHub Issues!

---

## Local Development

```bash
# Install dependencies (Python 3.12+ and uv)
uv sync --all-groups

# Copy environment template
cp .env.example .env

# Run offline linter, formatter check, and full test suite
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# Test local SQLite backend (with Google Drive env vars or a gitignored local file in profile/resume/)
VECTOR_BACKEND=local uv run job-agent vectordb sync
VECTOR_BACKEND=local uv run job-agent query "FastAPI RAG LLM Pinecone Python"
VECTOR_BACKEND=local uv run job-agent run --dry-run --max-issues 3
```

---

## Configuration Files

- [`profile/preferences.yaml`](profile/preferences.yaml) — target roles, SG location rules, title/company filters, `require_sponsorship` toggle (default: flag SC/PR-only instead of hard-dropping), scoring thresholds, and GitHub repo showcase filters.
- [`profile/sources.yaml`](profile/sources.yaml) — MyCareersFuture search queries, curated Singapore tech ATS boards (Greenhouse, Lever, Ashby), and JobSpy settings.

## Privacy Note

- Your resume is fetched directly from **Google Drive** at runtime—no resume file is stored in this repository.
- `profile/resume/` is completely **gitignored** if you ever place a resume there for local-only testing.
- Before opening GitHub Issues, `job_agent.publisher.pii.scrub_pii` automatically redacts NRIC/FIN patterns, phone numbers, and Singapore postal codes.
- For a completely private job hunt while keeping this repository public, set `TARGET_ISSUES_REPO` and `TARGET_ISSUES_TOKEN` to point Issues to a separate private repository.
