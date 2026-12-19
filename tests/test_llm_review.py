from unittest.mock import Mock, patch

from app.llm_review import _ollama_json, _parse_model_json, explain_match, improve_resume
from app.schemas import CandidateProfile, JobListing, MatchExplanation


def profile_and_job() -> tuple[CandidateProfile, JobListing]:
    profile = CandidateProfile(redacted_text="Built FastAPI APIs with Python and SQL.", skills=["Python", "FastAPI", "SQL"])
    job = JobListing(
        id="job", source="test", title="Backend Engineer", company="Example", location="Remote",
        industries=[], job_types=[], description="Build Python FastAPI services with PostgreSQL. Kubernetes experience is preferred.",
        source_url="https://example.com/job", published_at=None,
    )
    return profile, job


def test_local_review_accepts_only_grounded_match_evidence() -> None:
    profile, job = profile_and_job()
    response = {
        "matches": [{
            "summary": "The resume and job both mention FastAPI services.",
            "resume_evidence": "Built FastAPI APIs",
            "job_evidence": "FastAPI services",
        }],
        "gaps_to_review": [{
            "summary": "The job mentions Kubernetes, which the resume does not clearly mention.",
            "job_evidence": "Kubernetes experience is preferred",
        }],
        "takeaway": "Review whether Kubernetes experience should be stated if accurate.",
    }
    with patch("app.llm_review._ollama_json", return_value=response):
        result = explain_match(profile, job)

    assert result.matches[0].resume_evidence == "Built FastAPI APIs"
    assert result.gaps_to_review[0].job_evidence == "Kubernetes experience is preferred"


def test_match_explanation_keeps_a_complete_takeaway_beyond_old_character_limit() -> None:
    takeaway = "The candidate has relevant experience. " * 10 + "Review the job's specific requirements."
    assert len(takeaway) > 320
    result = MatchExplanation.model_validate({"takeaway": takeaway})
    assert result.takeaway == takeaway
    assert "maxLength" not in MatchExplanation.model_json_schema()["properties"]["takeaway"]


def test_local_review_accepts_job_title_and_punctuation_variations() -> None:
    profile, job = profile_and_job()
    response = {
        "matches": [{
            "summary": "The title and resume both indicate backend work.",
            "resume_evidence": "Built FastAPI APIs with Python and SQL",
            "job_evidence": "Backend Engineer",
        }],
        "gaps_to_review": [],
        "takeaway": "Review the role details.",
    }
    with patch("app.llm_review._ollama_json", return_value=response):
        result = explain_match(profile, job)

    assert result.matches[0].job_evidence == "Backend Engineer"


def test_local_review_replaces_a_semantic_paraphrase_with_resume_source_text() -> None:
    profile, job = profile_and_job()
    response = {
        "matches": [{
            "summary": "The resume supports Python API development.",
            "resume_evidence": "Candidate developed Python APIs.",
            "job_evidence": "FastAPI services",
        }],
        "gaps_to_review": [],
        "takeaway": "Review the role details.",
    }
    with patch("app.llm_review._ollama_json", return_value=response), patch(
        "app.llm_review._semantic_resume_evidence", return_value=("Built FastAPI APIs with Python and SQL.", "semantic_support")
    ):
        result = explain_match(profile, job)

    point = result.matches[0]
    assert point.resume_evidence == "Built FastAPI APIs with Python and SQL."
    assert point.resume_evidence_level == "semantic_support"


def test_local_review_shows_unverified_claim_without_false_source_quote_and_skips_bad_tips() -> None:
    profile, job = profile_and_job()
    with patch("app.llm_review._ollama_json", return_value={
        "matches": [{"summary": "Unsupported", "resume_evidence": "Java", "job_evidence": "FastAPI services"}],
        "gaps_to_review": [],
        "takeaway": "Unsupported",
    }):
        explanation = explain_match(profile, job)

    assert explanation.matches == []
    assert explanation.unverified_matches == ["Unsupported"]
    assert explanation.limited
    assert "Unsupported" not in explanation.takeaway
    assert "Java" not in explanation.model_dump_json()

    with patch("app.llm_review._ollama_json", return_value={
        "rubric_id": "new-grad-engineering-v1",
        "tips": [{"rule_id": "invented-rule", "status": "improve", "resume_evidence": "Built FastAPI APIs", "recommendation": "Unsupported"}],
    }):
        result = improve_resume(profile, job)

    assert result.tips == []


def test_local_review_keeps_verified_points_when_another_quote_is_invalid() -> None:
    profile, job = profile_and_job()
    with patch("app.llm_review._ollama_json", return_value={
        "matches": [
            {"summary": "Both texts mention FastAPI.", "resume_evidence": "Built FastAPI APIs",
             "job_evidence": "FastAPI services"},
            {"summary": "Unsupported", "resume_evidence": "Java", "job_evidence": "FastAPI services"},
        ],
        "gaps_to_review": [
            {"summary": "Review Kubernetes experience.", "job_evidence": "Kubernetes experience is preferred"},
            {"summary": "Unsupported", "job_evidence": "Go experience required"},
        ],
        "takeaway": "Unsupported",
    }):
        result = explain_match(profile, job)

    assert [point.summary for point in result.matches] == ["Both texts mention FastAPI."]
    assert [point.summary for point in result.gaps_to_review] == ["Review Kubernetes experience."]
    assert result.unverified_matches == ["Unsupported"]
    assert result.unverified_gaps_to_review == ["Unsupported"]
    assert result.limited
    assert "Unsupported" not in result.takeaway
    assert "Go experience required" not in result.model_dump_json()


def test_local_review_filters_example_metrics_not_found_in_source_text() -> None:
    profile, job = profile_and_job()
    with patch("app.llm_review._ollama_json", return_value={
        "rubric_id": "new-grad-engineering-v1",
        "tips": [
            {
                "rule_id": "outcome-bullets",
                "status": "improve",
                "resume_evidence": "Built FastAPI APIs with Python and SQL.",
                    "job_evidence": "FastAPI services",
                "recommendation": "Add a metric such as 100 requests per second.",
            },
            {
                "rule_id": "outcome-bullets",
                "status": "improve",
                "resume_evidence": "Built FastAPI APIs with Python and SQL.",
                    "job_evidence": "FastAPI services",
                "recommendation": "Add a truthful scope or outcome if one exists.",
            },
        ],
    }):
        result = improve_resume(profile, job)

    assert [tip.recommendation for tip in result.tips] == ["Add a truthful scope or outcome if one exists."]


def test_local_review_parses_a_json_object_inside_model_formatting() -> None:
    assert _parse_model_json("Here is the result:\n```json\n{\"ok\": true}\n```") == {"ok": True}


def test_local_review_retries_malformed_model_json_once() -> None:
    malformed = Mock()
    malformed.raise_for_status.return_value = None
    malformed.json.return_value = {"done_reason": "stop", "message": {"content": "not json"}}
    valid = Mock()
    valid.raise_for_status.return_value = None
    valid.json.return_value = {"done_reason": "stop", "message": {"content": '{"ok": true}'}}

    with patch("app.llm_review.httpx.post", side_effect=[malformed, valid]) as request:
        result = _ollama_json("test", {"type": "object"})

    assert result == {"ok": True}
    assert request.call_count == 2
