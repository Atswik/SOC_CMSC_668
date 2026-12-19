from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
from pydantic import ValidationError

MODEL_HOME = Path(".model-cache")
os.environ.setdefault("HF_HOME", str(MODEL_HOME))

from sentence_transformers import SentenceTransformer

from .schemas import CandidateProfile, JobListing, SemanticJobMatch

MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_CACHE = MODEL_HOME / "hub"


class JobIndexError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(
        MODEL_NAME,
        cache_folder=str(MODEL_CACHE),
        local_files_only=os.environ.get("ALLOW_MODEL_DOWNLOAD") != "1",
    )


def job_text(job: JobListing) -> str:
    parts = [
        f"Job title: {job.title}",
        f"Industries: {', '.join(job.industries)}",
        f"Job type: {', '.join(job.job_types)}",
        f"Description: {job.description}",
    ]
    return "\n".join(part for part in parts if not part.endswith(": "))


def load_job_snapshot(path: Path) -> list[JobListing]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_jobs = payload["jobs"]
        if not isinstance(raw_jobs, list):
            raise JobIndexError("The job snapshot has an invalid jobs list.")
        return [JobListing.model_validate(job) for job in raw_jobs]
    except (OSError, json.JSONDecodeError, KeyError, ValidationError) as error:
        raise JobIndexError("The job snapshot could not be read.") from error


def create_job_index(jobs: list[JobListing], index_path: Path, metadata_path: Path) -> int:
    if not jobs:
        raise JobIndexError("The job snapshot contains no jobs to index.")

    vectors = load_embedding_model().encode(
        [job_text(job) for job in jobs],
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_path, ids=np.array([job.id for job in jobs]), vectors=vectors)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL_NAME,
        "dimensions": int(vectors.shape[1]),
        "count": len(jobs),
        "source_snapshot": "data/jobicy_jobs.json",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return int(vectors.shape[1])


def ranked_indices(vectors: np.ndarray, query_vector: np.ndarray, limit: int) -> list[int]:
    if vectors.ndim != 2 or query_vector.ndim != 1 or vectors.shape[1] != query_vector.shape[0]:
        raise JobIndexError("The job index vectors are invalid.")
    return np.argsort(-(vectors @ query_vector))[:limit].tolist()


def semantic_search(profile: CandidateProfile, snapshot_path: Path, index_path: Path, limit: int) -> list[SemanticJobMatch]:
    jobs = {job.id: job for job in load_job_snapshot(snapshot_path)}
    try:
        with np.load(index_path) as index:
            ids = index["ids"].astype(str)
            vectors = index["vectors"]
    except (OSError, KeyError, ValueError) as error:
        raise JobIndexError("The job index could not be read.") from error

    query_text = "\n".join(
        [
            f"Candidate profile: {profile.redacted_text}",
            f"Skills: {', '.join(profile.skills)}",
        ]
    )
    query_vector = load_embedding_model().encode(query_text, normalize_embeddings=True, convert_to_numpy=True)
    matches: list[SemanticJobMatch] = []
    for position in ranked_indices(vectors, query_vector, limit):
        job = jobs.get(ids[position])
        if job:
            matches.append(SemanticJobMatch(job=job, semantic_score=float(vectors[position] @ query_vector)))
    return matches
