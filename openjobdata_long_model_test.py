"""Time a longer-context local model against BGE on the same 40 jobs."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sentence_transformers import SentenceTransformer

from app.job_index import job_text, load_embedding_model
from app.schemas import JobListing
from openjobdata_text_recipe_test import compact_text


SOURCE = Path("evaluation/openjobdata_text_recipe_1000.json")
OUTPUT = Path("evaluation/openjobdata_long_model_40.json")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    source = json.loads(SOURCE.read_text())
    selected = np.linspace(0, 999, 40, dtype=int).tolist()
    jobs = [JobListing(
        id=source["jobs"][i]["id"], source="OpenJobData", title=source["jobs"][i]["title"],
        company=source["jobs"][i]["company"], location="Not specified", industries=[], job_types=[],
        description=source["jobs"][i]["description"], source_url="https://example.com", published_at=None,
    ) for i in selected]
    profiles = json.loads(Path("evaluation/profiles.json").read_text())
    queries = [f"Candidate profile: {p['redacted_text']}\nSkills: {', '.join(p['skills'])}" for p in profiles]
    bge = load_embedding_model()
    gte = SentenceTransformer("Alibaba-NLP/gte-modernbert-base", cache_folder=".model-cache/hub", local_files_only=True)
    gte.max_seq_length = 1024
    runs = {}
    for name, model, texts, batch in (
        ("bge_current", bge, [job_text(j) for j in jobs], 32),
        ("bge_compact", bge, [compact_text(j, bge.tokenizer, bge.max_seq_length) for j in jobs], 32),
        ("gte_full_1024", gte, [job_text(j) for j in jobs], 8),
    ):
        model.encode(texts[:1], normalize_embeddings=True, show_progress_bar=False)
        start = perf_counter()
        job_vectors = model.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        seconds = perf_counter() - start
        query_vectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        scores = query_vectors @ job_vectors.T
        runs[name] = {
            "encode_seconds": round(seconds, 2),
            "dimensions": int(job_vectors.shape[1]),
            "texts_over_limit": sum(len(model.tokenizer.encode(t, add_special_tokens=True)) > model.max_seq_length for t in texts),
            "top_10": [[{"row": selected[int(i)], "score": round(float(row[i]), 4)} for i in np.argsort(-row)[:10]] for row in scores],
        }
        print(name, runs[name]["encode_seconds"], flush=True)
    OUTPUT.write_text(json.dumps({
        "source": str(SOURCE),
        "sampling": "40 evenly spaced rows from the same 1000-job sample; timing only, too few for quality claims",
        "gte_max_tokens_used": 1024,
        "profile_ids": [p["id"] for p in profiles],
        "runs": runs,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
