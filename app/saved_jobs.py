"""Persistent job bookmarks and application status for the local, single-user demo."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .schemas import SavedJob


DB_PATH = Path("data/saved_jobs.sqlite3")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.execute(
        """CREATE TABLE IF NOT EXISTS saved_jobs (
            source TEXT NOT NULL,
            job_id TEXT NOT NULL,
            job_json TEXT NOT NULL,
            bookmarked INTEGER NOT NULL,
            applied INTEGER NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (source, job_id)
        )"""
    )
    return connection


def list_saved_jobs() -> list[SavedJob]:
    with closing(_connect()) as connection:
        rows = connection.execute(
            "SELECT job_json, bookmarked, applied FROM saved_jobs ORDER BY updated_at DESC"
        ).fetchall()
    return [SavedJob(job=json.loads(job_json), bookmarked=bool(bookmarked), applied=bool(applied))
            for job_json, bookmarked, applied in rows]


def applied_job_keys() -> set[tuple[str, str]]:
    with closing(_connect()) as connection:
        return set(connection.execute("SELECT source, job_id FROM saved_jobs WHERE applied = 1").fetchall())


def set_saved_job(state: SavedJob) -> SavedJob:
    with closing(_connect()) as connection:
        with connection:
            if not state.bookmarked and not state.applied:
                connection.execute(
                    "DELETE FROM saved_jobs WHERE source = ? AND job_id = ?",
                    (state.job.source, state.job.id),
                )
            else:
                connection.execute(
                    """INSERT INTO saved_jobs (source, job_id, job_json, bookmarked, applied, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(source, job_id) DO UPDATE SET
                         job_json = excluded.job_json,
                         bookmarked = excluded.bookmarked,
                         applied = excluded.applied,
                         updated_at = excluded.updated_at""",
                    (state.job.source, state.job.id, state.job.model_dump_json(),
                     int(state.bookmarked), int(state.applied), datetime.now(timezone.utc).isoformat()),
                )
    return state
