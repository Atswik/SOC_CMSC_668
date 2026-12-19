"""Compare current truncation with a 512-token, requirement-aware job text."""

import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as parquet

from app.job_index import job_text, load_embedding_model
from app.schemas import CandidateProfile, JobListing


SOURCE = Path("data/openjobdata_jobs_100k.parquet")
PROFILES = Path("evaluation/profiles.json")
OUTPUT = Path("evaluation/openjobdata_text_recipe_1000.json")
SECTION = re.compile(
    r"\b(responsibilities|what you(?:'|’)?ll do|what you will do|"
    r"your role|key duties|qualifications|requirements|what we(?:'|’)?re looking for|"
    r"what we look for|what you(?:'|’)?ll bring|skills and experience)\b",
    re.IGNORECASE,
)
QUALIFICATION = re.compile(r"qualifications|requirements|looking for|look for|bring|skills and experience", re.I)


def compact_text(job: JobListing, tokenizer, max_length: int) -> str:
    prefix = f"Job title: {job.title}\nDescription: "
    available = max_length - len(tokenizer.encode(prefix, add_special_tokens=False)) - 2
    if available < 100:
        raise ValueError("Job title leaves too little room for the description")
    ids = tokenizer.encode(job.description, add_special_tokens=False)
    if len(ids) <= available:
        return prefix + job.description

    matches = list(SECTION.finditer(job.description))
    duties = next((m for m in matches if not QUALIFICATION.search(m.group())), None)
    requirements = next((m for m in matches if QUALIFICATION.search(m.group())), None)
    if duties and requirements:
        starts = [duties, requirements]
        lengths = [available // 2, available - available // 2]
    elif duties or requirements:
        starts = [None, duties or requirements]
        lengths = [available // 3, available - available // 3]
    else:
        starts = [None, "end"]
        lengths = [available // 2, available - available // 2]

    excerpts = []
    for marker, length in zip(starts, lengths):
        if marker == "end":
            excerpt = ids[-length:]
        else:
            start = len(tokenizer.encode(job.description[:marker.start()], add_special_tokens=False)) if marker else 0
            excerpt = ids[start:start + length]
        excerpts.append(tokenizer.decode(excerpt, skip_special_tokens=True))
    result = prefix + "\n".join(excerpts)
    while len(tokenizer.encode(result, add_special_tokens=True)) > max_length:
        result = tokenizer.decode(tokenizer.encode(result, add_special_tokens=False)[:-2], skip_special_tokens=True)
    return result


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    table = parquet.read_table(SOURCE)
    total = table.num_rows
    positions = np.linspace(0, total - 1, 1000, dtype=int)
    rows = table.take(positions).to_pylist()
    jobs = [JobListing(
        id=row["posting_id"], source="OpenJobData", title=row["title"],
        company=row["company"], location=row["country"] or "Not specified",
        industries=[], job_types=[], description=row["description"],
        source_url=row["apply_url"], published_at=None,
    ) for row in rows]
    profile_cases = json.loads(PROFILES.read_text())
    profiles = [CandidateProfile.model_validate(p) for p in profile_cases]
    model = load_embedding_model()
    tokenizer = model.tokenizer
    baseline = [job_text(job) for job in jobs]
    compact = [compact_text(job, tokenizer, model.max_seq_length) for job in jobs]
    assert all(len(tokenizer.encode(text, add_special_tokens=True)) <= model.max_seq_length for text in compact)
    queries = [f"Candidate profile: {p.redacted_text}\nSkills: {', '.join(p.skills)}" for p in profiles]
    query_vectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    methods = {}
    for name, texts in (("current", baseline), ("compact", compact)):
        started = perf_counter()
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        elapsed = perf_counter() - started
        scores = query_vectors @ vectors.T
        methods[name] = {
            "encode_seconds": round(elapsed, 2),
            "top_10": [np.argsort(-row)[:10].tolist() for row in scores],
            "scores": scores,
        }
    rankings = []
    for case, current, short in zip(profile_cases, methods["current"]["top_10"], methods["compact"]["top_10"]):
        rankings.append({
            "profile_id": case["id"],
            "top_10_overlap": len(set(current) & set(short)),
            "current": [{"row": int(i), "score": round(float(methods["current"]["scores"][len(rankings), i]), 4)} for i in current],
            "compact": [{"row": int(i), "score": round(float(methods["compact"]["scores"][len(rankings), i]), 4)} for i in short],
        })
    report = {
        "source": str(SOURCE),
        "sampling": "1000 evenly spaced rows from the deterministic 100000-job selection",
        "model": "BAAI/bge-small-en-v1.5",
        "model_max_tokens": model.max_seq_length,
        "current_over_limit": sum(len(tokenizer.encode(text, add_special_tokens=True)) > model.max_seq_length for text in baseline),
        "compact_over_limit": 0,
        "current_encode_seconds": methods["current"]["encode_seconds"],
        "compact_encode_seconds": methods["compact"]["encode_seconds"],
        "jobs": [{"id": j.id, "title": j.title, "company": j.company, "description": j.description} for j in jobs],
        "rankings": rankings,
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"jobs", "rankings"}} | {
        "overlap_by_profile": {row["profile_id"]: row["top_10_overlap"] for row in rankings}
    }, indent=2))


if __name__ == "__main__":
    main()
