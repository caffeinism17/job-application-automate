from __future__ import annotations

from datetime import UTC, datetime, timedelta

from job_agent.agent.filters import (
    apply_hard_filters,
    detect_work_auth_flag,
    extract_monthly_salary_range_sgd,
)
from job_agent.config import (
    AdzunaSourceConfig,
    ATSSourceConfig,
    JSearchSourceConfig,
    MCFSourceConfig,
    PreferencesConfig,
)
from job_agent.models import JobPosting
from job_agent.sources.adzuna import AdzunaSource
from job_agent.sources.ats import ATSSource
from job_agent.sources.base import make_dedup_key
from job_agent.sources.jsearch import JSearchSource
from job_agent.sources.mcf import MyCareersFutureSource


def _job(**overrides) -> JobPosting:
    now = datetime.now(UTC)
    defaults = {
        "job_uid": "mcf:1",
        "source": "mcf",
        "source_job_id": "1",
        "company": "FinStack SG",
        "title": "AI Application Engineer",
        "location": "Singapore",
        "description": "Build LLM and RAG systems in Python.",
        "apply_url": "https://example.com/1",
        "salary_min_sgd": 8000,
        "posted_at": now - timedelta(days=1),
        "dedup_key": make_dedup_key("FinStack SG", "AI Application Engineer"),
    }
    defaults.update(overrides)
    return JobPosting(**defaults)


def test_work_auth_detection_and_flag_vs_drop() -> None:
    assert detect_work_auth_flag("Only Singapore Citizens and PR need apply") == "sc_pr_only"
    assert detect_work_auth_flag("Candidates must pass G50 security clearance") == "sc_pr_only"
    assert detect_work_auth_flag("Unable to sponsor EP or work pass") == "no_sponsorship"
    assert detect_work_auth_flag("Open to global applicants") == "none"

    jobs = [
        _job(job_uid="1", description="Singapore Citizen only role."),
        _job(job_uid="2", description="No visa sponsorship available."),
        _job(job_uid="3", description="Global role in Singapore."),
        _job(job_uid="4", location="London, UK"),
        _job(job_uid="5", title="Software Engineering Intern"),
        _job(job_uid="6", salary_min_sgd=4000),
    ]

    prefs = PreferencesConfig()
    prefs.filters.min_monthly_salary_sgd = 6000
    prefs.filters.require_sponsorship = False

    kept, dropped = apply_hard_filters(jobs, prefs)
    assert [j.job_uid for j in kept] == ["1", "2", "3"]
    assert [j.work_auth_flag for j in kept] == ["sc_pr_only", "no_sponsorship", "none"]
    reasons = {j.job_uid: r for j, r in dropped}
    assert reasons == {
        "4": "non_singapore",
        "5": "excluded_title",
        "6": "below_salary",
    }

    # Turning require_sponsorship=True converts flags into hard drops.
    prefs.filters.require_sponsorship = True
    kept2, dropped2 = apply_hard_filters(jobs, prefs)
    assert [j.job_uid for j in kept2] == ["3"]
    reasons2 = {j.job_uid: r for j, r in dropped2}
    assert reasons2["1"] == "work_auth_sc_pr_only"
    assert reasons2["2"] == "work_auth_no_sponsorship"


def test_mcf_source_parses_jobs_and_fetches_detail_when_needed(httpx_mock) -> None:
    httpx_mock.add_response(
        url="https://api.mycareersfuture.gov.sg/v2/jobs?search=ai+engineer&limit=100&page=0",
        json={
            "results": [
                {
                    "uuid": "abc-123",
                    "title": "AI Engineer",
                    "description": "<p>Short</p>",
                    "postedCompany": {"name": "TechSG Pte Ltd"},
                    "salary": {
                        "minimum": 7000,
                        "maximum": 11000,
                        "type": {"salaryType": "Monthly"},
                    },
                    "employmentTypes": [{"employmentType": "Full Time"}],
                    "skills": [{"skill": "Python"}, {"skill": "RAG"}],
                    "address": {"districts": [{"location": "Marina Bay"}]},
                    "metadata": {"newPostingDate": "2026-12-27"},
                }
            ]
        },
    )
    httpx_mock.add_response(
        url="https://api.mycareersfuture.gov.sg/v2/jobs/abc-123",
        json={
            "description": "<p>Full description about building RAG &amp; LLM apps in Singapore.</p>"
        },
    )

    src = MyCareersFutureSource(
        MCFSourceConfig(enabled=True, queries=["ai engineer"], max_pages_per_query=1),
        delay_seconds=0.0,
    )
    jobs = src.fetch()
    assert len(jobs) == 1
    assert jobs[0].job_uid == "mcf:abc-123"
    assert jobs[0].salary_min_sgd == 7000
    assert "RAG & LLM" in jobs[0].description
    assert jobs[0].skills == ["Python", "RAG"]


def test_ats_source_filters_sg_and_survives_404(httpx_mock) -> None:
    httpx_mock.add_response(
        url="https://boards-api.greenhouse.io/v1/boards/stripe/jobs?content=true",
        json={
            "jobs": [
                {
                    "id": 101,
                    "title": "Software Engineer, AI Platform",
                    "location": {"name": "Singapore"},
                    "absolute_url": "https://stripe.com/jobs/101",
                    "content": "<p>Build AI services in SG.</p>",
                    "updated_at": "2026-12-26T10:00:00Z",
                },
                {
                    "id": 102,
                    "title": "Software Engineer",
                    "location": {"name": "Dublin, Ireland"},
                    "absolute_url": "https://stripe.com/jobs/102",
                    "content": "<p>EU role.</p>",
                },
            ]
        },
    )
    httpx_mock.add_response(
        url="https://boards-api.greenhouse.io/v1/boards/missing-co/jobs?content=true",
        status_code=404,
    )
    httpx_mock.add_response(
        url="https://api.lever.co/v0/postings/grab?mode=json",
        json=[
            {
                "id": "lever-1",
                "text": "Senior Backend Engineer",
                "categories": {"location": "Singapore", "commitment": "Full-time"},
                "descriptionPlain": "Build scalable backend APIs in Go/Python.",
                "applyUrl": "https://jobs.lever.co/grab/lever-1/apply",
                "createdAt": 1766700000000,
            }
        ],
    )
    httpx_mock.add_response(
        url="https://api.ashbyhq.com/posting-api/job-board/openai?includeCompensation=true",
        json={
            "jobs": [
                {
                    "id": "ashby-1",
                    "title": "Forward Deployed AI Engineer",
                    "location": "APAC",
                    "secondaryLocations": [
                        {
                            "location": "Singapore",
                            "address": {"addressCountry": "Singapore"},
                        }
                    ],
                    "descriptionPlain": "Partner with SG enterprises on LLM apps.",
                    "applyUrl": "https://jobs.ashbyhq.com/openai/ashby-1",
                    "publishedAt": "2026-12-27T08:00:00Z",
                }
            ]
        },
    )

    src = ATSSource(
        ATSSourceConfig(
            enabled=True,
            greenhouse=["stripe", "missing-co"],
            lever=["grab"],
            ashby=["openai"],
        )
    )
    jobs = src.fetch()
    assert {j.job_uid for j in jobs} == {
        "ats:greenhouse:stripe:101",
        "ats:lever:grab:lever-1",
        "ats:ashby:openai:ashby-1",
    }


def test_adzuna_source_parses_jobs_and_skips_without_keys(httpx_mock) -> None:
    cfg = AdzunaSourceConfig(enabled=True, country="sg", queries=["ai engineer", "llm engineer"])
    # Missing keys -> silently skipped without HTTP calls.
    assert AdzunaSource(cfg, app_id="", app_key="").fetch() == []

    httpx_mock.add_response(
        url="https://api.adzuna.com/v1/api/jobs/sg/search/1?app_id=id1&app_key=key1&what=ai+engineer&results_per_page=50&max_days_old=7&content-type=application%2Fjson",
        json={
            "results": [
                {
                    "id": "adz-1",
                    "title": "<b>AI Engineer</b>",
                    "company": {"display_name": "Nova AI"},
                    "location": {"display_name": "Singapore"},
                    "description": "<p>Build LLM agents in Python.</p>",
                    "redirect_url": "https://adzuna.sg/job/adz-1",
                    "salary_min": 96000,
                    "salary_max": 120000,
                    "salary_is_predicted": 1,
                    "contract_type": "permanent",
                    "created": "2026-12-28T05:00:00Z",
                }
            ]
        },
    )
    # Second query triggers 429 -> logged and skipped without failing run.
    httpx_mock.add_response(
        url="https://api.adzuna.com/v1/api/jobs/sg/search/1?app_id=id1&app_key=key1&what=llm+engineer&results_per_page=50&max_days_old=7&content-type=application%2Fjson",
        status_code=429,
    )

    jobs = AdzunaSource(cfg, app_id="id1", app_key="key1").fetch()
    assert len(jobs) == 1
    assert jobs[0].job_uid == "adzuna:sg:adz-1"
    assert jobs[0].source == "adzuna"
    assert jobs[0].title == "AI Engineer"
    assert jobs[0].salary_min_sgd == 8000
    assert jobs[0].salary_max_sgd == 10000
    assert "(est.)" in (jobs[0].salary_text or "")


def test_jsearch_source_parses_jobs_and_skips_without_key(httpx_mock) -> None:
    cfg = JSearchSourceConfig(
        enabled=True,
        country="sg",
        queries=["AI Engineer in Singapore", "LLM Engineer in Singapore"],
    )
    # Missing RapidAPI key -> skipped without HTTP calls.
    assert JSearchSource(cfg, rapidapi_key="").fetch() == []

    httpx_mock.add_response(
        url="https://jsearch.p.rapidapi.com/search?query=AI+Engineer+in+Singapore&page=1&num_pages=1&date_posted=week&country=sg&employment_types=FULLTIME",
        json={
            "status": "OK",
            "data": [
                {
                    "job_id": "js-1",
                    "job_title": "AI Application Engineer",
                    "employer_name": "Vector Labs",
                    "job_location": "Singapore",
                    "job_description": "Full JD building RAG systems with Pinecone and Gemini.",
                    "job_apply_link": "https://vectorlabs.sg/apply/1",
                    "job_employment_type": "FULLTIME",
                    "job_salary_string": "SGD 9,000 - 12,000/month",
                    "job_posted_at_datetime_utc": "2026-12-28T09:00:00.000Z",
                }
            ],
        },
    )
    # Second query triggers 429 -> logged and skipped without failing run.
    httpx_mock.add_response(
        url="https://jsearch.p.rapidapi.com/search?query=LLM+Engineer+in+Singapore&page=1&num_pages=1&date_posted=week&country=sg&employment_types=FULLTIME",
        status_code=429,
    )

    jobs = JSearchSource(cfg, rapidapi_key="rapid-test-key").fetch()
    assert len(jobs) == 1
    assert jobs[0].job_uid == "jsearch:js-1"
    assert jobs[0].source == "jsearch"
    assert jobs[0].company == "Vector Labs"
    assert jobs[0].apply_url == "https://vectorlabs.sg/apply/1"
    req = httpx_mock.get_requests()[0]
    assert req.headers["x-rapidapi-key"] == "rapid-test-key"
    assert req.headers["x-rapidapi-host"] == "jsearch.p.rapidapi.com"


def test_salary_range_extraction_and_sponsorship_exclusion() -> None:
    assert extract_monthly_salary_range_sgd("SGD 5,000 - 7,500 / month") == (5000, 7500)
    assert extract_monthly_salary_range_sgd("S$6.5k - S$9.5k") == (6500, 9500)
    assert extract_monthly_salary_range_sgd("SGD 72,000 - 84,000 / year") == (6000, 7000)
    assert extract_monthly_salary_range_sgd("Up to 10,000 users and SGD 50 voucher") == (None, None)

    assert (
        detect_work_auth_flag("We do not provide visa sponsorship for this role.")
        == "no_sponsorship"
    )
    assert (
        detect_work_auth_flag("Must work without requiring work pass sponsorship.")
        == "no_sponsorship"
    )
    assert detect_work_auth_flag("Open to Singapore residents only.") == "sc_pr_only"

    prefs = PreferencesConfig()
    prefs.filters.min_monthly_salary_sgd = 8000
    prefs.filters.require_sponsorship = True

    jobs = [
        _job(job_uid="low_range", salary_min_sgd=None, salary_text="SGD 5,000 - 7,500 / month"),
        _job(job_uid="span_range", salary_min_sgd=None, salary_text="SGD 6,500 - 9,500 / month"),
        _job(job_uid="low_single", salary_min_sgd=None, description="Pay is SGD 6,000 monthly."),
        _job(job_uid="low_annual", salary_min_sgd=None, salary_text="SGD 72,000 - 84,000 / year"),
        _job(job_uid="undisclosed", salary_min_sgd=None, salary_text=None),
        _job(
            job_uid="no_spon",
            salary_min_sgd=10000,
            description="We do not offer visa sponsorship.",
        ),
        _job(
            job_uid="sc_only",
            salary_min_sgd=10000,
            description="Singapore residents only.",
        ),
    ]

    kept, dropped = apply_hard_filters(jobs, prefs)
    assert [j.job_uid for j in kept] == ["span_range", "undisclosed"]
    reasons = {j.job_uid: r for j, r in dropped}
    assert reasons == {
        "low_range": "below_salary",
        "low_single": "below_salary",
        "low_annual": "below_salary",
        "no_spon": "work_auth_no_sponsorship",
        "sc_only": "work_auth_sc_pr_only",
    }
