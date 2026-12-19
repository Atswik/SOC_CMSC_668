"""Prepare blind relevance labels and score fixed ranking variants on the active index."""

import csv
import json
from hashlib import sha256
from math import log2
import os
from pathlib import Path
import sys

from app.openjobdata_index import ACTIVE_MANIFEST_PATH, active_semantic_search
from app.ranking import add_skill_evidence, deduplicate_matches, experience_screen
from app.schemas import CandidateProfile


ROOT = Path(__file__).resolve().parent
RUN = ROOT / os.environ.get("SOC_EVAL_RUN", "hybrid_current_index_2026-12-01")
WEIGHTS = (0.0, 0.03, 0.05)
FIELDS = ("profile_id", "profile_summary", "candidate_profile", "job_id", "job_title", "company", "location", "url", "job_description", "relevance_0_1_2", "notes")


def rankings(profile: CandidateProfile, candidates):
    with_skills = add_skill_evidence(profile, experience_screen(profile, candidates))
    output = {}
    for weight in WEIGHTS:
        def score(match):
            total = len(match.matched_skills) + len(match.possible_gaps)
            return match.semantic_score + weight * len(match.matched_skills) / total if total else match.semantic_score

        output[str(weight)] = [match.job.id for match in deduplicate_matches(sorted(with_skills, key=score, reverse=True))[:10]]
    return output, {match.job.id: match.job for match in with_skills}


def prepare() -> None:
    if RUN.exists():
        raise SystemExit(f"Frozen evaluation already exists: {RUN}")
    profiles = json.loads((ROOT / "profiles.json").read_text())
    active = ACTIVE_MANIFEST_PATH.read_bytes()
    all_rows = []
    results = []
    for case in profiles:
        profile = CandidateProfile.model_validate(case)
        candidates = active_semantic_search(profile, 50)
        if candidates is None:
            raise SystemExit("The 100,000-job index is not active.")
        variants, jobs = rankings(profile, candidates)
        ids = set().union(*map(set, variants.values()))
        for job_id in ids:
            job = jobs[job_id]
            all_rows.append({
                "profile_id": case["id"], "profile_summary": case["summary"],
                "candidate_profile": profile.redacted_text, "job_id": job_id,
                "job_title": job.title, "company": job.company, "location": job.location,
                "url": job.source_url, "job_description": job.description,
                "relevance_0_1_2": "", "notes": "",
            })
        results.append({"profile_id": case["id"], "variants": variants})
    all_rows.sort(key=lambda row: sha256(f"{row['profile_id']}:{row['job_id']}".encode()).digest())
    RUN.mkdir()
    with (RUN / "labels_blind.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)
    (RUN / "rankings.json").write_text(json.dumps({
        "active_manifest_sha256": sha256(active).hexdigest(),
        "profile_source": "evaluation/profiles.json; five synthetic profiles",
        "weights": WEIGHTS, "profiles": results,
    }, indent=2) + "\n")
    print(f"Prepared {len(all_rows)} blind candidate/job pairs across {len(profiles)} profiles in {RUN}")


def score() -> None:
    run = json.loads((RUN / "rankings.json").read_text())
    if sha256(ACTIVE_MANIFEST_PATH.read_bytes()).hexdigest() != run["active_manifest_sha256"]:
        raise SystemExit("The active index changed after this evaluation was prepared.")
    with (RUN / "labels_blind.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    keys = [(row["profile_id"], row["job_id"]) for row in rows]
    if len(set(keys)) != len(keys) or any(row["relevance_0_1_2"] not in {"0", "1", "2"} for row in rows):
        raise SystemExit("Each candidate/job pair needs one relevance grade: 0, 1, or 2.")
    labels = {(row["profile_id"], row["job_id"]): int(row["relevance_0_1_2"]) for row in rows}
    expected = {(case["profile_id"], job_id) for case in run["profiles"] for ids in case["variants"].values() for job_id in ids}
    if set(labels) != expected:
        raise SystemExit("Labels do not match the frozen ranking candidates.")

    def dcg(grades):
        return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))

    report = {
        "label_source": "labels_blind.csv; rater identity is not verified by this script",
        "labels_sha256": sha256((RUN / "labels_blind.csv").read_bytes()).hexdigest(),
        "label_counts": {grade: sum(row["relevance_0_1_2"] == grade for row in rows) for grade in ("0", "1", "2")},
        "profiles": [],
    }
    for case in run["profiles"]:
        profile_id = case["profile_id"]
        all_grades = [grade for (name, _), grade in labels.items() if name == profile_id]
        ideal = dcg(sorted(all_grades, reverse=True)[:10])
        metrics = {}
        for weight, ids in case["variants"].items():
            grades = [labels[(profile_id, job_id)] for job_id in ids]
            metrics[weight] = {
                "ndcg_at_10": round(dcg(grades) / ideal if ideal else 0.0, 4),
                "good_fit_at_10": round(sum(grade == 2 for grade in grades) / 10, 4),
            }
        report["profiles"].append({"profile_id": profile_id, "weights": metrics})
    report["mean"] = {
        weight: {metric: round(sum(case["weights"][weight][metric] for case in report["profiles"]) / len(report["profiles"]), 4)
                 for metric in ("ndcg_at_10", "good_fit_at_10")}
        for weight in map(str, WEIGHTS)
    }
    (RUN / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["mean"], indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    elif sys.argv[1:] == ["score"]:
        score()
    else:
        raise SystemExit("Usage: python -m evaluation.current_index_hybrid prepare|score")
