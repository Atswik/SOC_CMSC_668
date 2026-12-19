from __future__ import annotations

from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re

import httpx

from .schemas import JobListing

JOBICY_URL = "https://jobicy.com/api/v2/remote-jobs"
TECH_INDUSTRIES = frozenset(
    {
        "Cybersecurity",
        "Data Science & Analytics",
        "DevOps & Infrastructure",
        "QA & Testing",
        "Software Engineering",
        "Technical Support",
    }
)


class JobicyError(RuntimeError):
    pass


def clean_job_description(value: str) -> str:
    value = html.unescape(value)
    value = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def is_technology_job(raw_job: dict[str, object]) -> bool:
    industries = raw_job.get("jobIndustry", [])
    return isinstance(industries, list) and bool(TECH_INDUSTRIES.intersection(industries))


def normalize_job(raw_job: dict[str, object]) -> JobListing | None:
    description = clean_job_description(str(raw_job.get("jobDescription", "")))
    required = ("id", "jobTitle", "companyName", "url")
    if not description or any(not raw_job.get(field) for field in required):
        return None

    industries = raw_job.get("jobIndustry", [])
    job_types = raw_job.get("jobType", [])
    return JobListing(
        id=str(raw_job["id"]),
        source="Jobicy",
        title=str(raw_job["jobTitle"]),
        company=str(raw_job["companyName"]),
        location=str(raw_job.get("jobGeo", "Remote")),
        industries=[str(item) for item in industries] if isinstance(industries, list) else [],
        job_types=[str(item) for item in job_types] if isinstance(job_types, list) else [],
        description=description,
        source_url=str(raw_job["url"]),
        published_at=str(raw_job.get("pubDate", "")) or None,
    )


def fetch_jobicy_jobs(limit: int, client: httpx.Client | None = None) -> list[JobListing]:
    jobs: list[JobListing] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    owns_client = client is None
    client = client or httpx.Client(timeout=30)

    try:
        while len(jobs) < limit:
            params: dict[str, object] = {"count": min(100, limit - len(jobs))}
            if cursor:
                params["cursor"] = cursor
            response = client.get(JOBICY_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            raw_jobs = payload.get("jobs", [])
            if not isinstance(raw_jobs, list):
                raise JobicyError("Jobicy returned an invalid jobs list.")

            for raw_job in raw_jobs:
                if isinstance(raw_job, dict) and is_technology_job(raw_job):
                    job = normalize_job(raw_job)
                    if job:
                        jobs.append(job)
                        if len(jobs) == limit:
                            return jobs

            cursor = payload.get("nextCursor")
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                return jobs
            seen_cursors.add(cursor)
    except httpx.HTTPError as error:
        raise JobicyError("Could not fetch jobs from Jobicy.") from error
    finally:
        if owns_client:
            client.close()


def save_job_snapshot(jobs: list[JobListing], path: Path) -> None:
    snapshot = {
        "source": "Jobicy",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "count": len(jobs),
        "jobs": [job.model_dump() for job in jobs],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
