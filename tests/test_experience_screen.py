from datetime import date
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app import saved_jobs
from app.main import app
from app.ranking import deduplicate_matches, documented_experience, experience_screen, required_experience
from app.schemas import CandidateProfile, JobListing, SemanticJobMatch


@pytest.fixture(autouse=True)
def isolated_saved_jobs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(saved_jobs, "DB_PATH", tmp_path / "saved_jobs.sqlite3")


def _match(job_id: str, description: str) -> SemanticJobMatch:
    return SemanticJobMatch(
        job=JobListing(id=job_id, source="test", title="Engineer", company="Example", location="Remote",
                       industries=[], job_types=[], description=description, source_url="https://example.com", published_at=None),
        semantic_score=0.8,
    )


def test_dates_count_overlapping_work_once() -> None:
    resume = "Experience\nEngineer, Jun 2021 – Jul 2024\nIntern, Jun 2022 - Aug 2022\nProjects\nMay 2015 - May 2020"
    assert documented_experience(resume, date(2026, 12, 1)) == 38
    assert documented_experience("EXPERIENCE\nResearch Engineer\nApril 2026 - September 2026", date(2026, 12, 1)) == 6
    assert documented_experience("Four years of professional experience.") == 48
    assert documented_experience("Python engineer", date(2026, 12, 1)) is None
    assert documented_experience("WORK EXPERIENCE_____\nEngineer\nJun 2021 - Jul 2024", date(2026, 12, 1)) == 38
    assert documented_experience("Engineer\nJun 2021 - Jul 2024\nIntern\nJan 2020 - May 2020\nEducation\nBS", date(2026, 12, 1)) == 43
    assert documented_experience("Project\nJun 2021 - Jul 2024\nEducation\nBS", date(2026, 12, 1)) is None
    assert documented_experience("WORK EXPERIENCE_____\nEngineer\nSept 2017 - Present", date(2026, 12, 1)) == 112
    assert documented_experience("Designer\nAugust 2021 -\nEngineer\nJan 2020 - Dec 2020", date(2026, 12, 1)) is None
    assert documented_experience("Employment History\nEngineer 08/2018 - present\nIntern 05/2015 - 08/2018\nEducation\nBS", date(2026, 12, 1)) == 140
    assert documented_experience("Work Experience\nManager August 2013 to August 2021", date(2026, 12, 1)) == 97
    assert documented_experience("4+ years of analytical and process-oriented experience") == 48
    assert documented_experience("Software engineer with three years of Python backend development.") == 36
    assert documented_experience("Frontend engineer with three years of JavaScript, TypeScript, React, and responsive web application development.") == 36


def test_only_explicit_minimums_filter_documented_shortfall() -> None:
    profile = CandidateProfile(redacted_text="Experience\nEngineer, Jun 2021 – Jul 2024\nEducation\nBS", skills=[])
    jobs = [
        _match("senior", "Requires 5+ years of professional experience."),
        _match("eligible", "Minimum 3 years of experience required."),
        _match("preferred", "5 years of experience preferred."),
        _match("unclear", "Work with experienced engineers."),
    ]
    assert [match.job.id for match in experience_screen(profile, jobs)] == ["eligible", "preferred", "unclear"]
    assert required_experience("5 years of experience preferred.") is None
    assert required_experience("Qualifications: 3+ years of professional software development experience.") == 3
    assert required_experience("What we're looking for - 4+ years building high-quality web products") == 4
    assert required_experience("0–2 years experience building web applications") == 0
    assert required_experience("Three years of engineering experience required.") == 3
    assert required_experience("Vacation increases after three years.") is None
    assert required_experience("OUR IDEAL ENGINEER WILL HAVE: 2+ years of professional experience building mobile applications.") == 2
    assert required_experience("Required: 6+ years software engineering experience - 2+ years at a startup") == 6
    assert required_experience("3 years of experience required; 5 years of experience preferred") == 3
    assert required_experience("3 years of Python experience or 5 years of Java experience") is None
    assert required_experience("WHAT'S REQUIRED 5+ years of data engineering experience. Building on more than 30 years of investing experience, our firm serves clients.") == 5
    assert required_experience("WHAT’S REQUIRED 5+ years of data engineering experience in software or related fields 2+ years of Python experience. About our firm. Building on more than 30 years of investing experience.") == 5
    assert required_experience("At least 3 years of experience working with online products.") == 3
    assert required_experience("Education, Training, and Experience 7+ years of professional software engineering experience. Demonstrated experience owning systems.") == 7
    assert required_experience("Required Qualifications Active TS/SCI with this Customer. Bachelor’s degree in Computer Science, Engineering, or related field 14+ years of software development experience Strong experience with React.") == 14
    assert required_experience("Qualifications Bachelor’s degree is required. Minimum 5 years in data analytics or related Preferred experience with data science methods.") == 5
    assert required_experience("Expected Experience: 3+ Years") == 3
    assert required_experience("Preferred qualifications: 5 years of professional experience.") is None
    assert required_experience("Role Requirements 5+ years of experience in data science, engineering, or analytics") == 5
    assert required_experience("Skills and requirements: 3+ years of experience as a Data Scientist") == 3
    assert required_experience("nMinimum of 7 years of combined front-end development and data visualization experience.") == 7
    assert required_experience("Requirements: 3-6+ years relevant experience") == 3
    assert required_experience("Requirements: Bachelor’s degree in Statistics, Data Science, or a related field and 5+ years of experience in a senior analytics role.") == 5
    assert required_experience("Minimum Qualifications Clearance: Top Secret Clearance, must be active. We do not have the ability to sponsor clearances Citizenship: Must be a U.S. Citizen. We cannot sponsor visas 20 years of Software Engineering experience on programs of similar scope.") == 20
    assert len(experience_screen(CandidateProfile(redacted_text="Engineer", skills=[]), jobs)) == 4


def test_recommendation_fills_results_after_screening() -> None:
    jobs = [_match("too-senior", "Requires 5 years of experience.")]
    jobs += [_match(str(number), "Build Python services.") for number in range(10)]
    for number, job in enumerate(jobs[1:]):
        job.job.title = f"Engineer {number}"
    with patch("app.main.active_semantic_search", return_value=jobs) as search:
        response = TestClient(app).post("/recommend", json={"redacted_text": "Experience\nEngineer, Jun 2021 – Jul 2024", "skills": []})
    assert response.status_code == 200
    assert [match["job"]["id"] for match in response.json()["matches"]] == [str(number) for number in range(10)]
    search.assert_called_once_with(CandidateProfile(redacted_text="Experience\nEngineer, Jun 2021 – Jul 2024", skills=[]), 50)


def test_flattened_qualification_is_screened_in_both_ranking_modes() -> None:
    senior = _match("senior", "Education, Training, and Experience 7+ years of professional software engineering experience.")
    junior = _match("junior", "Requirements: 0–2 years of professional software engineering experience.")
    profile = {"redacted_text": "Experience\nEngineer, Jun 2026 – Sep 2026", "skills": []}
    for method in ("semantic", "hybrid"):
        with patch("app.main.active_semantic_search", return_value=[senior, junior]):
            response = TestClient(app).post(f"/recommend?method={method}", json=profile)
        assert response.status_code == 200
        assert [match["job"]["id"] for match in response.json()["matches"]] == ["junior"]


def test_us_only_filters_before_experience_screen_and_refills_results() -> None:
    jobs = [_match("foreign", "Build Python services.")]
    jobs[0].job.location = "Toronto, Canada"
    jobs += [_match(str(number), "Build Python services.") for number in range(10)]
    for number, job in enumerate(jobs[1:]):
        job.job.location = "New York, United States"
        job.job.title = f"Engineer {number}"
    with patch("app.main.active_semantic_search", return_value=jobs) as search:
        response = TestClient(app).post("/recommend?us_only=true", json={"redacted_text": "Python engineer", "skills": []})
    assert response.status_code == 200
    assert [match["job"]["id"] for match in response.json()["matches"]] == [str(number) for number in range(10)]
    search.assert_called_once_with(CandidateProfile(redacted_text="Python engineer", skills=[]), 200)


def test_duplicate_jobs_keep_distinct_locations_and_requirements() -> None:
    first = _match("first", "Build Python services and maintain APIs. This role works with customers.")
    near_copy = _match("copy", "Build Python services and maintain APIs. This role works with customers!")
    other_place = _match("other-place", first.job.description)
    other_place.job.location = "United States"
    other_requirements = _match("other-role", "Requires 8 years of experience leading security teams.")
    assert [match.job.id for match in deduplicate_matches([first, near_copy, other_place, other_requirements])] == ["first", "other-place", "other-role"]


def test_both_recommendation_modes_collapse_near_copies() -> None:
    first = _match("first", "Build Python services and maintain APIs. This role works with customers.")
    copy = _match("copy", "Build Python services and maintain APIs. This role works with customers!")
    other = _match("other", "Lead a design research program for customers.")
    for method in ("semantic", "hybrid"):
        with patch("app.main.active_semantic_search", return_value=[first, copy, other]):
            response = TestClient(app).post(f"/recommend?method={method}", json={"redacted_text": "Python engineer", "skills": []})
        assert response.status_code == 200
        assert [match["job"]["id"] for match in response.json()["matches"]] == ["first", "other"]
