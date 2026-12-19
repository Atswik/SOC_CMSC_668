from io import BytesIO
from unittest.mock import patch

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

import numpy as np

from app.job_index import job_text, ranked_indices
from app.jobs import is_technology_job, normalize_job
from app.main import app
from app.schemas import JobListing, SemanticJobMatch

client = TestClient(app)


def pdf_bytes(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    output = document.tobytes()
    document.close()
    return output


def docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def test_pdf_profile_redacts_pii_and_detects_skills() -> None:
    response = client.post(
        "/profile",
        files={"file": ("resume.pdf", pdf_bytes("Ada\nada@example.com\n555-555-1212\nPython FastAPI SQL"), "application/pdf")},
    )

    assert response.status_code == 200
    profile = response.json()
    assert "ada@example.com" not in profile["redacted_text"]
    assert "555-555-1212" not in profile["redacted_text"]
    assert profile["skills"] == ["Python", "FastAPI", "SQL"]


def test_docx_profile_extracts_text() -> None:
    response = client.post(
        "/profile",
        files={"file": ("resume.docx", docx_bytes("Experience with Docker and AWS"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )

    assert response.status_code == 200
    assert response.json()["skills"] == ["Docker", "AWS"]


def test_profile_rejects_unsupported_files() -> None:
    response = client.post("/profile", files={"file": ("resume.txt", b"Python", "text/plain")})

    assert response.status_code == 415


def test_normalize_jobicy_technology_job() -> None:
    raw_job = {
        "id": 42,
        "jobTitle": "Python Backend Engineer",
        "companyName": "Example Co.",
        "jobGeo": "USA",
        "jobIndustry": ["Software Engineering"],
        "jobType": ["Full-Time"],
        "jobDescription": "<p>Build <strong>FastAPI</strong> services.</p>",
        "url": "https://jobicy.com/jobs/42",
        "pubDate": "2026-10-19",
    }

    assert is_technology_job(raw_job)
    job = normalize_job(raw_job)
    assert job is not None
    assert job.description == "Build FastAPI services."
    assert job.industries == ["Software Engineering"]


def test_job_text_keeps_the_searchable_job_fields() -> None:
    job = JobListing(
        id="42",
        source="Jobicy",
        title="Python Backend Engineer",
        company="Example Co.",
        location="USA",
        industries=["Software Engineering"],
        job_types=["Full-Time"],
        description="Build FastAPI services.",
        source_url="https://jobicy.com/jobs/42",
        published_at=None,
    )

    text = job_text(job)
    assert "Python Backend Engineer" in text
    assert "Software Engineering" in text
    assert "Build FastAPI services." in text


def test_ranked_indices_returns_highest_cosine_scores_first() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [0.8, 0.2]])
    query = np.array([1.0, 0.0])

    assert ranked_indices(vectors, query, 2) == [0, 2]


def test_semantic_recommendations_add_skill_evidence_without_reranking() -> None:
    def match(job_id: str, description: str, similarity: float) -> SemanticJobMatch:
        return SemanticJobMatch(
            job=JobListing(
                id=job_id,
                source="Jobicy",
                title="Engineer",
                company="Example",
                location="Remote",
                industries=[],
                job_types=[],
                description=description,
                source_url=f"https://jobicy.com/jobs/{job_id}",
                published_at=None,
            ),
            semantic_score=similarity,
        )

    matches = [match("first", "Java development", 0.8), match("second", "Python development", 0.7)]
    with patch("app.main.active_semantic_search", return_value=None), patch("app.main.semantic_search", return_value=matches):
        response = client.post("/recommend", json={"redacted_text": "Python engineer", "skills": ["Python"]})

    assert response.status_code == 200
    results = response.json()["matches"]
    assert [result["job"]["id"] for result in results] == ["first", "second"]
    assert [result["semantic_score"] for result in results] == [0.8, 0.7]
    assert results[0]["matched_skills"] == []
    assert results[0]["possible_gaps"] == ["Java"]
    assert results[1]["matched_skills"] == ["Python"]
    assert results[1]["possible_gaps"] == []
    assert all("hybrid_score" not in result for result in results)


def test_hybrid_recommendations_return_transparent_skill_and_duration_signals() -> None:
    match = SemanticJobMatch(
        job=JobListing(
            id="python-role",
            source="test",
            title="Python Engineer",
            company="Example",
            location="Remote",
            industries=[],
            job_types=[],
            description="Python work. Requires 5+ years of professional experience.",
            source_url="https://example.com/python-role",
            published_at=None,
        ),
        semantic_score=0.8,
    )
    with patch("app.main.active_semantic_search", return_value=None), patch("app.main.semantic_search", return_value=[match]):
        response = client.post(
            "/recommend?method=hybrid",
            json={"redacted_text": "Python engineer with six years of experience.", "skills": ["Python"]},
        )

    assert response.status_code == 200
    result = response.json()["matches"][0]
    assert result["hybrid_score"] > result["semantic_score"]
    assert result["skill_coverage"] == 1.0
    assert result["job_experience_signals"] == ["5+ years of professional experience"]
    assert result["resume_experience_signals"] == ["six years of experience"]
