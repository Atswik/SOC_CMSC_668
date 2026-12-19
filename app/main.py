from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from .job_index import JobIndexError, create_job_index, load_job_snapshot, semantic_search
from .jobs import JobicyError, fetch_jobicy_jobs, save_job_snapshot
from .llm_review import ReviewError, explain_match, improve_resume
from .openjobdata_index import active_semantic_search, load_active_index
from .ranking import add_skill_evidence, deduplicate_matches, experience_screen, hybrid_rerank, is_us_location
from .resume import ResumeError, detect_skills, extract_text, redact_pii
from .saved_jobs import applied_job_keys, list_saved_jobs, set_saved_job
from .schemas import CandidateProfile, JobIndexResult, JobReviewRequest, JobSyncResult, MatchExplanation, RecommendationResult, ResumeTips, SavedJob

app = FastAPI(title="Semantic Resume-to-Job Matching Service")


@app.on_event("startup")
def load_verified_openjobdata_index() -> None:
    """Warm the new index only after an explicit successful activation."""
    load_active_index()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/profile", response_model=CandidateProfile)
async def create_profile(file: UploadFile = File(...)) -> CandidateProfile:
    try:
        text = extract_text(file.filename or "", await file.read())
    except ResumeError as error:
        status_code = 415 if "supported" in str(error) else 422
        raise HTTPException(status_code=status_code, detail=str(error)) from error

    redacted_text = redact_pii(text)
    return CandidateProfile(
        redacted_text=redacted_text,
        skills=detect_skills(redacted_text),
    )


@app.post("/jobs/sync", response_model=JobSyncResult)
def sync_jobs(limit: int = Query(default=1000, ge=1, le=1000)) -> JobSyncResult:
    try:
        jobs = fetch_jobicy_jobs(limit)
    except JobicyError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    snapshot_path = Path("data/jobicy_jobs.json")
    save_job_snapshot(jobs, snapshot_path)
    return JobSyncResult(source="Jobicy", count=len(jobs), snapshot_path=str(snapshot_path))


@app.post("/jobs/index", response_model=JobIndexResult)
def index_jobs() -> JobIndexResult:
    snapshot_path = Path("data/jobicy_jobs.json")
    index_path = Path("data/jobicy_index.npz")
    metadata_path = Path("data/jobicy_index_metadata.json")
    try:
        jobs = load_job_snapshot(snapshot_path)
        dimensions = create_job_index(jobs, index_path, metadata_path)
    except JobIndexError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return JobIndexResult(
        count=len(jobs),
        dimensions=dimensions,
        index_path=str(index_path),
        metadata_path=str(metadata_path),
    )


@app.post("/recommend", response_model=RecommendationResult)
async def recommend(
    profile: CandidateProfile,
    limit: int = Query(default=10, ge=1, le=10),
    method: str = Query(default="semantic", pattern="^(semantic|hybrid)$"),
    us_only: bool = False,
) -> RecommendationResult:
    applied = applied_job_keys()
    candidate_limit = (200 if us_only else max(limit, 50)) + len(applied)
    try:
        matches = active_semantic_search(profile, candidate_limit)
        if matches is None:
            matches = semantic_search(
                profile,
                Path("data/jobicy_jobs.json"),
                Path("data/jobicy_index.npz"),
                candidate_limit,
            )
    except JobIndexError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    matches = [match for match in matches if (match.job.source, match.job.id) not in applied]
    if us_only:
        matches = [match for match in matches if is_us_location(match.job.location)]
    if method == "hybrid":
        return RecommendationResult(matches=hybrid_rerank(profile, matches, limit))
    return RecommendationResult(matches=add_skill_evidence(profile, deduplicate_matches(experience_screen(profile, matches))[:limit]))


@app.get("/jobs/saved", response_model=list[SavedJob])
def saved_jobs() -> list[SavedJob]:
    return list_saved_jobs()


@app.put("/jobs/saved", response_model=SavedJob)
def save_job(state: SavedJob) -> SavedJob:
    return set_saved_job(state)


@app.post("/review/match", response_model=MatchExplanation)
def review_match(request: JobReviewRequest) -> MatchExplanation:
    try:
        return explain_match(request.profile, request.job)
    except ReviewError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/review/tips", response_model=ResumeTips)
def review_tips(request: JobReviewRequest) -> ResumeTips:
    try:
        return improve_resume(request.profile, request.job)
    except ReviewError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
