from typing import Literal

from pydantic import BaseModel, Field


class CandidateProfile(BaseModel):
    redacted_text: str = Field(min_length=1)
    skills: list[str]


class JobListing(BaseModel):
    id: str
    source: str
    title: str
    company: str
    location: str
    industries: list[str]
    job_types: list[str]
    description: str = Field(min_length=1)
    source_url: str
    published_at: str | None


class JobSyncResult(BaseModel):
    source: str
    count: int
    snapshot_path: str


class JobIndexResult(BaseModel):
    count: int
    dimensions: int
    index_path: str
    metadata_path: str


class SemanticJobMatch(BaseModel):
    job: JobListing
    semantic_score: float
    matched_skills: list[str] = Field(default_factory=list, description="Recognized skills found in both the profile and job text.")
    possible_gaps: list[str] = Field(
        default_factory=list,
        description="Recognized skills mentioned in the job text but absent from the profile; not verified job requirements.",
    )
    job_experience_signals: list[str] = Field(
        default_factory=list,
        description="Short job-text excerpts that mention years of experience; not verified requirements.",
    )
    resume_experience_signals: list[str] = Field(
        default_factory=list,
        description="Short resume-text excerpts that mention years of experience; not a calculation of total experience.",
    )


class HybridJobMatch(SemanticJobMatch):
    hybrid_score: float
    skill_coverage: float | None = Field(
        default=None,
        description="Overlap among recognized skills mentioned in the job text; used only by experimental hybrid ordering.",
    )


class RecommendationResult(BaseModel):
    matches: list[SemanticJobMatch | HybridJobMatch]


class SavedJob(BaseModel):
    job: JobListing
    bookmarked: bool = False
    applied: bool = False


class JobReviewRequest(BaseModel):
    profile: CandidateProfile
    job: JobListing


class MatchPoint(BaseModel):
    summary: str = Field(min_length=1)
    resume_evidence: str = Field(min_length=1, max_length=220)
    job_evidence: str = Field(min_length=1, max_length=220)
    resume_evidence_level: Literal["direct_quote", "semantic_support"] = "direct_quote"


class GapPoint(BaseModel):
    summary: str = Field(min_length=1)
    job_evidence: str = Field(min_length=1, max_length=220)


class MatchExplanation(BaseModel):
    gaps_to_review: list[GapPoint] = Field(default_factory=list, max_length=2)
    matches: list[MatchPoint] = Field(default_factory=list, max_length=2)
    unverified_matches: list[str] = Field(default_factory=list, max_length=2)
    unverified_gaps_to_review: list[str] = Field(default_factory=list, max_length=2)
    takeaway: str = Field(min_length=1)
    limited: bool = False


class ResumeTip(BaseModel):
    rule_id: str = Field(min_length=1)
    status: Literal["improve", "looks_good", "cannot_assess"]
    resume_evidence: str | None = None
    job_evidence: str = Field(min_length=1, max_length=220)
    recommendation: str = Field(min_length=1)
    resume_evidence_level: Literal["direct_quote", "semantic_support"] = "direct_quote"


class ResumeTips(BaseModel):
    rubric_id: str
    tips: list[ResumeTip] = Field(default_factory=list, max_length=4)
