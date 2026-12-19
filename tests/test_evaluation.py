from app.evaluation import ndcg_at_10
from app.ranking import add_skill_evidence, hybrid_rerank
from app.schemas import CandidateProfile, JobListing, SemanticJobMatch


def test_hybrid_ranking_and_graded_ndcg() -> None:
    profile = CandidateProfile(redacted_text="Python SQL engineer", skills=["Python", "SQL"])

    def match(job_id: str, description: str, similarity: float) -> SemanticJobMatch:
        job = JobListing(
            id=job_id,
            source="Jobicy",
            title="Engineer",
            company="Example",
            location="Remote",
            industries=["Software Engineering"],
            job_types=["Full-Time"],
            description=description,
            source_url=f"https://jobicy.com/jobs/{job_id}",
            published_at=None,
        )
        return SemanticJobMatch(job=job, semantic_score=similarity)

    results = hybrid_rerank(
        profile,
        [match("unmatched", "Java and React development", 0.72), match("matched", "Python and SQL development", 0.7)],
        2,
    )
    assert [result.job.id for result in results] == ["matched", "unmatched"]
    assert results[0].matched_skills == ["Python", "SQL"]
    assert results[1].possible_gaps == ["Java", "React"]
    assert ndcg_at_10(["matched", "unmatched"], {"matched": 2, "unmatched": 0}, [0, 2]) == 1.0


def test_evidence_keeps_year_mentions_as_text_signals() -> None:
    profile = CandidateProfile(redacted_text="Python engineer with three years of backend work.", skills=["Python"])
    job = JobListing(
        id="years", source="test", title="Python Engineer", company="Example", location="Remote",
        industries=[], job_types=[], description="Requires 5+ years of professional Python experience.",
        source_url="https://example.com/years", published_at=None,
    )

    evidence = add_skill_evidence(profile, [SemanticJobMatch(job=job, semantic_score=0.8)])[0]

    assert evidence.job_experience_signals == ["5+ years of professional Python experience"]
    assert evidence.resume_experience_signals == ["three years of backend work"]
