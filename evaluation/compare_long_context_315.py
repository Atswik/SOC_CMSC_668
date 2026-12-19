"""Compare 512 and 1024 tokens with the same model on frozen Jobicy jobs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer

from app.job_index import job_text, load_job_snapshot


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "evaluation/baseline_2026-10-19/jobs.json"
PROFILES = ROOT / "evaluation/profiles.json"
MODEL = "Alibaba-NLP/gte-modernbert-base"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-tokens", type=int, choices=[512, 1024], required=True)
    args = parser.parse_args()
    folder = ROOT / "evaluation" / f"gte_{args.max_tokens}_315"
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir()

    jobs = load_job_snapshot(SNAPSHOT)
    profiles = json.loads(PROFILES.read_text())
    model = SentenceTransformer(MODEL, cache_folder=str(ROOT / ".model-cache/hub"), local_files_only=True, device="cpu")
    model.max_seq_length = args.max_tokens
    texts = [job_text(job) for job in jobs]
    token_lengths = [len(model.tokenizer.encode(text, add_special_tokens=True)) for text in texts]
    queries = [f"Candidate profile: {case['redacted_text']}\nSkills: {', '.join(case['skills'])}" for case in profiles]
    query_lengths = [len(model.tokenizer.encode(text, add_special_tokens=True)) for text in queries]
    model.encode(texts[:1], normalize_embeddings=True, show_progress_bar=False)
    started = perf_counter()
    chunks = []
    for start in range(0, len(texts), 8):
        chunks.append(model.encode(
            texts[start:start + 8], batch_size=8, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        ))
        print(f"embedded {min(start + 8, len(texts))}/{len(texts)} jobs in {perf_counter() - started:.1f}s", flush=True)
    vectors = np.concatenate(chunks)
    seconds = perf_counter() - started
    query_vectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    assert vectors.shape[0] == len(jobs) == 315
    assert np.isfinite(vectors).all() and np.isfinite(query_vectors).all()
    scores = query_vectors @ vectors.T
    rankings = {
        case["id"]: [{"job_id": jobs[int(i)].id, "score": round(float(row[i]), 4)} for i in np.argsort(-row)[:10]]
        for case, row in zip(profiles, scores)
    }
    np.save(folder / "vectors.npy", vectors)
    report = {
        "model": MODEL, "max_tokens": args.max_tokens, "dimensions": int(vectors.shape[1]),
        "snapshot_sha256": sha256(SNAPSHOT.read_bytes()).hexdigest(),
        "profiles_sha256": sha256(PROFILES.read_bytes()).hexdigest(),
        "jobs": len(jobs), "jobs_over_limit": sum(length > args.max_tokens for length in token_lengths),
        "candidate_profiles_over_limit": sum(length > args.max_tokens for length in query_lengths),
        "job_embedding_seconds_after_warmup": round(seconds, 2), "rankings": rankings,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rankings"}, indent=2))


if __name__ == "__main__":
    main()
