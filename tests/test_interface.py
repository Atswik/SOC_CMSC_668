from pathlib import Path
from unittest.mock import patch

import pymupdf
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.main import app
from app import saved_jobs
from app.llm_review import ReviewError
from app.schemas import JobListing, SemanticJobMatch
from streamlit_app import match_resume


def test_interface_request_flow_from_pdf_to_semantic_results(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(saved_jobs, "DB_PATH", tmp_path / "saved_jobs.sqlite3")
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "Python engineer alex@example.com 555-555-1212")
    pdf = document.tobytes()
    document.close()

    match = SemanticJobMatch(
        job=JobListing(
            id="example-job",
            source="Jobicy",
            title="Python Engineer",
            company="Example",
            location="Remote",
            industries=["Software Engineering"],
            job_types=["Full-Time"],
            description="Build Python services.",
            source_url="https://example.com/job",
            published_at=None,
        ),
        semantic_score=0.8,
    )
    with patch("app.main.active_semantic_search", return_value=None), patch("app.main.semantic_search", return_value=[match]):
        profile, matches = match_resume("resume.pdf", pdf, TestClient(app))
        screen = AppTest.from_file(Path(__file__).resolve().parents[1] / "streamlit_app.py").run()
        screen.file_uploader[0].upload("resume.pdf", pdf, "application/pdf").run()
        with patch("httpx.Client", return_value=TestClient(app)):
            screen.button[0].click().run()

    assert profile["skills"] == ["Python"]
    assert "alex@example.com" not in profile["redacted_text"]
    assert "555-555-1212" not in profile["redacted_text"]
    assert [result["job"]["id"] for result in matches] == ["example-job"]
    assert matches[0]["matched_skills"] == ["Python"]
    assert "hybrid_score" not in matches[0]
    assert not screen.exception
    assert "Top match" in [heading.value for heading in screen.header]
    assert screen.toggle[0].label == "US jobs only"
    markdown = [item.value for item in screen.markdown]
    assert any("1. Python Engineer" in item for item in markdown)
    assert not any('class="job-score"' in item for item in markdown)
    assert any(item.value == "Matched skills: Python" for item in screen.caption)

    with patch("httpx.Client", return_value=TestClient(app)):
        screen.button(key="save-Jobicy-example-job").click().run()
        assert [tab.label for tab in screen.tabs] == ["Matches", "Saved jobs (1)", "Applied jobs (0)"]
        assert any("Saved for later" in item.value for item in screen.markdown)
        screen.button(key="apply-Jobicy-example-job").click().run()
        assert [tab.label for tab in screen.tabs] == ["Matches", "Saved jobs (0)", "Applied jobs (1)"]
        assert any("Applied · Hidden from future searches" in item.value for item in screen.markdown)
        screen.button(key="applied-apply-Jobicy-example-job").click().run()
        assert [tab.label for tab in screen.tabs] == ["Matches", "Saved jobs (1)", "Applied jobs (0)"]
        screen.button(key="save-Jobicy-example-job").click().run()
        screen.button(key="apply-Jobicy-example-job").click().run()
        assert [tab.label for tab in screen.tabs] == ["Matches", "Saved jobs (0)", "Applied jobs (1)"]
        screen.button(key="applied-apply-Jobicy-example-job").click().run()
        assert [tab.label for tab in screen.tabs] == ["Matches", "Saved jobs (0)", "Applied jobs (0)"]

    with (
        patch("app.main.explain_match", return_value={
            "takeaway": "Both texts mention Python.",
            "unverified_matches": ["Python experience may align."], "limited": True,
        }) as explain,
        patch("app.main.improve_resume", return_value={"rubric_id": "example", "tips": []}) as tips,
        patch("httpx.Client", return_value=TestClient(app)),
    ):
        screen.button(key="explain-example-job").click().run()
        screen.button(key="tips-example-job").click().run()
        assert "#### Resume tips" in [item.value for item in screen.markdown]
        screen.button(key="explain-example-job").click().run()
        assert "Both texts mention Python." in [item.value for item in screen.markdown]
        assert "Python experience may align. (unverified)" in [item.value for item in screen.markdown]
        assert any("Points marked unverified" in item.value for item in screen.caption)
        assert "#### Resume tips" not in [item.value for item in screen.markdown]
        screen.button(key="tips-example-job").click().run()
        assert "#### Resume tips" in [item.value for item in screen.markdown]
        explain.assert_called_once()
        tips.assert_called_once()

    del screen.session_state["explain-example-job-result"]
    with (
        patch("app.main.explain_match", side_effect=ReviewError("Unverified source text")),
        patch("httpx.Client", return_value=TestClient(app)),
    ):
        screen.button(key="explain-example-job").click().run()
    assert not screen.exception
    assert any("No verified explanation is available right now" in item.value for item in screen.markdown)
    assert any("Local review unavailable" in item.value for item in screen.caption)
    assert not any("Unverified source text" in item.value for item in screen.markdown)
    assert screen.button(key="retry-explain-example-job")

    with (
        patch("app.main.explain_match", return_value={"takeaway": "Review the job details."}) as retry,
        patch("httpx.Client", return_value=TestClient(app)),
    ):
        screen.button(key="retry-explain-example-job").click().run()
    assert retry.call_count == 1
    assert "Review the job details." in [item.value for item in screen.markdown]

    del screen.session_state["tips-example-job-result"]
    with (
        patch("app.main.improve_resume", side_effect=ReviewError("Unverified source text")),
        patch("httpx.Client", return_value=TestClient(app)),
    ):
        screen.button(key="tips-example-job").click().run()
    assert not screen.exception
    assert "Resume tips are unavailable right now." in [item.value for item in screen.markdown]
    assert screen.button(key="retry-tips-example-job")

    screen.file_uploader[0].upload("new-resume.pdf", pdf, "application/pdf").run()
    assert not screen.exception
    assert "Your matches will appear here" in [heading.value for heading in screen.header]


def test_saved_and_applied_jobs_persist_and_applied_jobs_leave_both_rankings(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(saved_jobs, "DB_PATH", tmp_path / "saved_jobs.sqlite3")
    jobs = [
        JobListing(
            id=f"job-{number}", source="OpenJobData", title=f"Python role {number}",
            company="Example", location="United States (Remote)", industries=[], job_types=[],
            description="Build Python services.", source_url=f"https://example.com/{number}", published_at=None,
        )
        for number in (1, 2)
    ]
    matches = [SemanticJobMatch(job=job, semantic_score=0.9 - number * 0.1)
               for number, job in enumerate(jobs)]
    profile = {"redacted_text": "Python engineer", "skills": ["Python"]}

    with patch("app.main.active_semantic_search", return_value=matches) as search:
        client = TestClient(app)
        assert client.get("/jobs/saved").json() == []
        saved = {"job": jobs[0].model_dump(mode="json"), "bookmarked": True, "applied": False}
        assert client.put("/jobs/saved", json=saved).status_code == 200
        assert len(TestClient(app).get("/jobs/saved").json()) == 1
        assert len(client.post("/recommend", json=profile).json()["matches"]) == 2

        saved["applied"] = True
        assert client.put("/jobs/saved", json=saved).json()["applied"] is True
        for method in ("semantic", "hybrid"):
            for us_only in (False, True):
                response = client.post("/recommend", params={"method": method, "us_only": us_only}, json=profile)
                assert [match["job"]["id"] for match in response.json()["matches"]] == ["job-2"]
        assert 51 in [call.args[1] for call in search.call_args_list]  # Fetch a replacement.

        saved["applied"] = False
        client.put("/jobs/saved", json=saved)
        assert len(client.post("/recommend", json=profile).json()["matches"]) == 2
        saved["bookmarked"] = False
        client.put("/jobs/saved", json=saved)
        assert TestClient(app).get("/jobs/saved").json() == []
