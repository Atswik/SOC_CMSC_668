from __future__ import annotations

import csv
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from shutil import copyfile
from statistics import median
from time import perf_counter

import numpy as np

from .job_index import MODEL_NAME, load_embedding_model, load_job_snapshot, semantic_search
from .ranking import hybrid_rerank
from .schemas import CandidateProfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "evaluation" / "baseline_2026-10-19"
DETAIL_FIELDS = [
    "profile_id", "profile_summary", "candidate_profile", "candidate_skills", "job_id", "job_title", "company", "location",
    "semantic_rank", "hybrid_rank", "semantic_score", "hybrid_score",
    "matched_skills", "possible_gaps", "url", "job_description", "relevance_0_1_2", "notes",
]
LABEL_FIELDS = [
    "profile_id", "profile_summary", "candidate_profile", "candidate_skills", "job_id", "job_title", "company", "location",
    "url", "job_description", "relevance_0_1_2", "notes",
]


def prepare() -> None:
    if RUN.exists():
        raise SystemExit(f"Evaluation run already exists: {RUN}")
    RUN.mkdir(parents=True)
    snapshot = RUN / "jobs.json"
    index = RUN / "index.npz"
    copyfile(ROOT / "data" / "jobicy_jobs.json", snapshot)
    copyfile(ROOT / "data" / "jobicy_index.npz", index)
    jobs = load_job_snapshot(snapshot)
    with np.load(index) as saved:
        ids = saved["ids"].astype(str).tolist()
    if ids != [job.id for job in jobs]:
        raise SystemExit("Job index IDs do not match the frozen snapshot.")

    profiles = json.loads((ROOT / "evaluation" / "profiles.json").read_text(encoding="utf-8"))
    load_embedding_model().encode("Model warm-up", normalize_embeddings=True)
    runs: list[dict[str, object]] = []
    label_rows: list[dict[str, object]] = []
    for case in profiles:
        profile = CandidateProfile.model_validate(case)
        started = perf_counter()
        candidates = semantic_search(profile, snapshot, index, 50)
        semantic_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        hybrid = hybrid_rerank(profile, candidates, 10)
        hybrid_ms = (perf_counter() - started) * 1000
        semantic = candidates[:10]
        semantic_ranks = {match.job.id: rank for rank, match in enumerate(semantic, 1)}
        hybrid_ranks = {match.job.id: rank for rank, match in enumerate(hybrid, 1)}
        by_id = {match.job.id: match for match in candidates}
        hybrid_by_id = {match.job.id: match for match in hybrid}
        for job_id in dict.fromkeys([*semantic_ranks, *hybrid_ranks]):
            match = by_id[job_id]
            reranked = hybrid_by_id.get(job_id)
            job = match.job
            label_rows.append(
                {
                    "profile_id": case["id"],
                    "profile_summary": case["summary"],
                    "candidate_profile": profile.redacted_text,
                    "candidate_skills": ", ".join(profile.skills),
                    "job_id": job_id,
                    "job_title": job.title,
                    "company": job.company,
                    "location": job.location,
                    "semantic_rank": semantic_ranks.get(job_id, ""),
                    "hybrid_rank": hybrid_ranks.get(job_id, ""),
                    "semantic_score": round(match.semantic_score, 4),
                    "hybrid_score": round(reranked.hybrid_score, 4) if reranked else "",
                    "matched_skills": ", ".join(reranked.matched_skills) if reranked else "",
                    "possible_gaps": ", ".join(reranked.possible_gaps) if reranked else "",
                    "url": job.source_url,
                    "job_description": job.description,
                    "relevance_0_1_2": "",
                    "notes": "",
                }
            )
        runs.append(
            {
                "profile_id": case["id"],
                "semantic_ids": list(semantic_ranks),
                "hybrid_ids": list(hybrid_ranks),
                "semantic_search_ms": round(semantic_ms, 2),
                "hybrid_rerank_ms": round(hybrid_ms, 2),
            }
        )

    with (RUN / "candidate_details.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=DETAIL_FIELDS)
        writer.writeheader()
        writer.writerows(label_rows)
    with (RUN / "labels_blind.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=LABEL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(label_rows)
    (RUN / "rankings.json").write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "snapshot_sha256": sha256(snapshot.read_bytes()).hexdigest(),
                "index_sha256": sha256(index.read_bytes()).hexdigest(),
                "job_count": len(jobs),
                "profiles": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Prepared {len(profiles)} profiles and {len(label_rows)} job pairs in {RUN}")


def ndcg_at_10(ids: list[str], labels: dict[str, int], ideal_pool: list[int]) -> float:
    def dcg(grades: list[int]) -> float:
        return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))

    ideal = dcg(sorted(ideal_pool, reverse=True)[:10])
    return dcg([labels[job_id] for job_id in ids]) / ideal if ideal else 0.0


def score(label_path: Path | None = None) -> None:
    rankings = json.loads((RUN / "rankings.json").read_text(encoding="utf-8"))
    if sha256((RUN / "jobs.json").read_bytes()).hexdigest() != rankings["snapshot_sha256"]:
        raise SystemExit("The frozen job snapshot changed.")
    if sha256((RUN / "index.npz").read_bytes()).hexdigest() != rankings["index_sha256"]:
        raise SystemExit("The frozen job index changed.")
    label_path = label_path or RUN / "labels_blind.csv"
    with label_path.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len({(row["profile_id"], row["job_id"]) for row in rows}) != len(rows):
        raise SystemExit("The labels file contains duplicate profile/job pairs.")
    if any(row["relevance_0_1_2"] not in {"0", "1", "2"} for row in rows):
        raise SystemExit("Assign relevance 0, 1, or 2 to every row before scoring.")

    report: dict[str, object] = {
        "model": rankings["model"],
        "job_count": rankings["job_count"],
        "label_source": label_path.name,
        "profiles": [],
    }
    for case in rankings["profiles"]:
        labels = {row["job_id"]: int(row["relevance_0_1_2"]) for row in rows if row["profile_id"] == case["profile_id"]}
        expected = set(case["semantic_ids"]) | set(case["hybrid_ids"])
        if set(labels) != expected:
            raise SystemExit(f"Labels do not match rankings for {case['profile_id']}.")
        results = {}
        for method in ("semantic", "hybrid"):
            ids = case[f"{method}_ids"]
            results[method] = {
                "precision_at_10": sum(labels[job_id] == 2 for job_id in ids) / 10,
                "ndcg_at_10": round(ndcg_at_10(ids, labels, list(labels.values())), 4),
            }
        report["profiles"].append({"profile_id": case["profile_id"], **results})
    for method in ("semantic", "hybrid"):
        report[method] = {
            metric: round(sum(case[method][metric] for case in report["profiles"]) / len(report["profiles"]), 4)
            for metric in ("precision_at_10", "ndcg_at_10")
        }
    report["latency_ms"] = {
        "median_semantic_search": round(median(case["semantic_search_ms"] for case in rankings["profiles"]), 2),
        "median_hybrid_rerank": round(median(case["hybrid_rerank_ms"] for case in rankings["profiles"]), 2),
        "median_hybrid_total": round(
            median(case["semantic_search_ms"] + case["hybrid_rerank_ms"] for case in rankings["profiles"]), 2
        ),
    }
    output_name = "results_codex.json" if label_path.name == "labels_codex.csv" else "results.json"
    (RUN / output_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["score"]:
        score()
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        raise SystemExit("Usage: python -m app.evaluation prepare|score [labels.csv]")
