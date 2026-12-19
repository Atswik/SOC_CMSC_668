"""Benchmark the existing local job-embedding recipe on 1,000 selected jobs."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as parquet

from app.job_index import MODEL_NAME, job_text, load_embedding_model
from app.schemas import JobListing
from openjobdata_select import JOBS_OUTPUT


REPORT = Path("data/openjobdata_embedding_benchmark_1000.json")


def main():
    if REPORT.exists():
        raise FileExistsError("Benchmark report already exists")
    reader = parquet.ParquetFile(JOBS_OUTPUT)
    rows = []
    for batch in reader.iter_batches(batch_size=1000):
        rows.extend(batch.to_pylist()[:1000 - len(rows)])
        if len(rows) == 1000:
            break
    texts = []
    for row in rows:
        job = JobListing(
            id=row["posting_id"], source="OpenJobData", title=row["title"],
            company=row["company"], location=row["country"] or "Not specified",
            industries=[], job_types=[], description=row["description"],
            source_url=row["apply_url"], published_at=None,
        )
        texts.append(job_text(job))

    start = perf_counter()
    model = load_embedding_model()
    model_load_seconds = perf_counter() - start
    model.encode(texts[:1], batch_size=1, normalize_embeddings=True, show_progress_bar=False)
    token_lengths = [len(model.tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in texts]
    start = perf_counter()
    vectors = model.encode(
        texts, batch_size=32, normalize_embeddings=True,
        show_progress_bar=False, convert_to_numpy=True,
    )
    encode_seconds = perf_counter() - start
    if vectors.shape[0] != 1000 or not np.isfinite(vectors).all():
        raise RuntimeError("Embedding output is incomplete or non-finite")

    report = {
        "source_snapshot": str(JOBS_OUTPUT),
        "model": MODEL_NAME,
        "sample_jobs": len(rows),
        "dimensions": int(vectors.shape[1]),
        "model_load_seconds": round(model_load_seconds, 2),
        "encode_seconds_after_warmup": round(encode_seconds, 2),
        "jobs_per_second": round(len(rows) / encode_seconds, 2),
        "model_max_tokens": model.max_seq_length,
        "texts_over_model_limit": sum(length > model.max_seq_length for length in token_lengths),
        "median_tokens": int(np.median(token_lengths)),
        "p90_tokens": int(np.percentile(token_lengths, 90)),
        "vectors_bytes_float32": int(vectors.astype(np.float32, copy=False).nbytes),
        "note": "One local run, after one warm-up text. It does not measure full-index build time or retrieval quality.",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
