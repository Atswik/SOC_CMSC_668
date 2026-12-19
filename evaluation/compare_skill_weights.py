"""Compare skill boosts on the frozen, externally labeled Qwen retrieval set."""

import json
from hashlib import sha256
from math import log2
from pathlib import Path

import numpy as np

from app.resume import detect_skills


HERE = Path(__file__).resolve().parent / "model_quality_2026-10-26"
WEIGHTS = (0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2)


def ndcg(grades: list[int], ideal: list[int]) -> float:
    def dcg(values: list[int]) -> float:
        return sum((2**grade - 1) / log2(rank + 1) for rank, grade in enumerate(values, 1))

    denominator = dcg(sorted(ideal, reverse=True)[:10])
    return dcg(grades[:10]) / denominator if denominator else 0.0


def main() -> None:
    manifest = json.loads((HERE / "manifest.json").read_text())
    if sha256((HERE / "test.parquet").read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise SystemExit("The labeled test set differs from its frozen manifest.")
    with np.load(HERE / "qwen_vectors.npz") as vectors:
        resume_vectors = vectors["resumes"]
        job_vectors = vectors["jobs"]
    assert resume_vectors.shape[0] == len(manifest["resumes"])
    assert job_vectors.shape[0] == len(manifest["jobs"])

    similarities = resume_vectors @ job_vectors.T
    resume_skills = [set(detect_skills(text)) for text in manifest["resumes"]]
    job_skills = [set(detect_skills(text)) for text in manifest["jobs"]]
    rows = []
    for index, query in enumerate(manifest["queries"]):
        labels = dict(query["pairs"])
        coverage = {
            job: len(resume_skills[index] & job_skills[job]) / len(job_skills[job]) if job_skills[job] else 0.0
            for job in labels
        }
        variants = {}
        for weight in WEIGHTS:
            ranked = sorted(labels, key=lambda job: (-float(similarities[index, job]) - weight * coverage[job], job))
            grades = [labels[job] for job in ranked[:10]]
            variants[str(weight)] = {
                "ndcg_at_10": ndcg(grades, list(labels.values())),
                "good_fit_at_10": sum(grade == 2 for grade in grades) / 10,
                "top_ids": ranked[:10],
            }
        rows.append({"domain": query["domain"], "split": "development" if index % 10 < 5 else "holdout", "variants": variants})

    def mean(split: str, weight: float, metric: str) -> float:
        return float(np.mean([row["variants"][str(weight)][metric] for row in rows if row["split"] == split]))

    selected = max(WEIGHTS, key=lambda weight: (mean("development", weight, "ndcg_at_10"), -weight))
    holdout_deltas = [
        row["variants"][str(selected)]["ndcg_at_10"] - row["variants"]["0.0"]["ndcg_at_10"]
        for row in rows if row["split"] == "holdout"
    ]
    rng = np.random.default_rng(20261201)
    bootstrap = np.mean(np.array(holdout_deltas)[rng.integers(0, len(holdout_deltas), (10000, len(holdout_deltas)))], axis=1)
    report = {
        "source": manifest["source"],
        "label_type": "External Qwen2.5-32B generated fit grades; not human judgments",
        "scope": "Only labeled pairs for 30 resumes and 71 jobs; no production OpenJobData results",
        "experience_screen": "Not applied; this experiment isolates the skill-weight effect",
        "formula": "cosine similarity + weight * (shared detected skills / detected job skills)",
        "split": "First five of each domain in frozen manifest for development; remaining five for holdout",
        "weights": list(WEIGHTS),
        "development_ndcg_at_10": {str(weight): round(mean("development", weight, "ndcg_at_10"), 4) for weight in WEIGHTS},
        "selected_weight": selected,
        "holdout": {
            str(weight): {
                metric: round(mean("holdout", weight, metric), 4)
                for metric in ("ndcg_at_10", "good_fit_at_10")
            }
            for weight in (0.0, selected, 0.03)
        },
        "holdout_selected_minus_semantic_ndcg": {
            "mean": round(float(np.mean(holdout_deltas)), 4),
            "bootstrap_95_percent_interval": [round(float(x), 4) for x in np.quantile(bootstrap, (0.025, 0.975))],
            "better_resumes": sum(delta > 0 for delta in holdout_deltas),
            "worse_resumes": sum(delta < 0 for delta in holdout_deltas),
            "unchanged_resumes": sum(delta == 0 for delta in holdout_deltas),
        },
    }
    output = Path(__file__).resolve().parent / "skill_weight_experiment_2026-12-01.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
