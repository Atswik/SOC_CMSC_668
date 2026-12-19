"""Compare two frozen embedding pipelines on externally labeled resume/job pairs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from math import log2
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "test.parquet"
DOMAINS = ("software", "data", "finance")
LABEL = {"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}
MODELS = {
    "bge": ("BAAI/bge-small-en-v1.5", 512),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", 8192),
}


def prepare():
    data = pq.read_table(SOURCE).to_pydict()
    by_resume = defaultdict(list)
    for row, resume in enumerate(data["resume"]):
        by_resume[resume].append(row)
    selected = []
    for domain in DOMAINS:
        eligible = [
            (resume, rows) for resume, rows in by_resume.items()
            if data["resume_domain"][rows[0]] == domain
            and {data["label"][row] for row in rows} == set(LABEL)
        ]
        eligible.sort(key=lambda item: sha256(item[0].encode()).digest())
        selected.extend(eligible[:10])
    assert len(selected) == 30
    jobs = list(dict.fromkeys(data["jd"][row] for _, rows in selected for row in rows))
    job_index = {job: index for index, job in enumerate(jobs)}
    manifest = {
        "source": "med2425/resume-job-fit-merged-v1 test split at f46f355",
        "source_sha256": sha256(SOURCE.read_bytes()).hexdigest(),
        "domains": DOMAINS,
        "resumes": [resume for resume, _ in selected],
        "jobs": jobs,
        "queries": [
            {"domain": data["resume_domain"][rows[0]],
             "pairs": [[job_index[data["jd"][row]], LABEL[data["label"][row]]] for row in rows]}
            for _, rows in selected
        ],
    }
    (HERE / "manifest.json").write_text(json.dumps(manifest) + "\n")
    print(f"Frozen {len(selected)} resumes, {len(jobs)} unique jobs, "
          f"{sum(len(q['pairs']) for q in manifest['queries'])} labeled pairs")


def embed(name):
    manifest = json.loads((HERE / "manifest.json").read_text())
    if sha256(SOURCE.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise SystemExit("Dataset changed after sample selection")
    model_name, limit = MODELS[name]
    model = SentenceTransformer(
        model_name, cache_folder=str(HERE.parent.parent / ".model-cache/hub"),
        local_files_only=True, device="cpu",
    )
    model.max_seq_length = limit
    vectors = []
    started = perf_counter()
    for kind, texts in (("resumes", manifest["resumes"]), ("jobs", manifest["jobs"])):
        inputs = [f"Candidate profile: {text}" for text in texts] if kind == "resumes" else texts
        longest = max(len(model.tokenizer.encode(text)) for text in inputs)
        if name == "qwen" and longest > limit:
            raise SystemExit(f"Qwen input exceeds {limit} tokens")
        chunks = []
        for index, text in enumerate(inputs):
            options = {"prompt_name": "query"} if name == "qwen" and kind == "resumes" else {}
            vector = model.encode(text, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False, **options)
            chunks.append(vector)
            if (index + 1) % 10 == 0 or index + 1 == len(inputs):
                print(f"{name} {kind}: {index + 1}/{len(inputs)} in {perf_counter() - started:.1f}s", flush=True)
        vectors.append(np.stack(chunks))
        print(f"{name} {kind} max tokens: {longest}", flush=True)
    if not all(np.isfinite(v).all() for v in vectors):
        raise SystemExit("Non-finite embedding")
    np.savez_compressed(HERE / f"{name}_vectors.npz", resumes=vectors[0], jobs=vectors[1])
    (HERE / f"{name}_timing.json").write_text(json.dumps({"seconds": round(perf_counter() - started, 2),
                                                         "dimension": int(vectors[0].shape[1])}) + "\n")


def ndcg(grades):
    return sum((2 ** grade - 1) / log2(rank + 1) for rank, grade in enumerate(grades, 1))


def score():
    manifest = json.loads((HERE / "manifest.json").read_text())
    values = {}
    for name in MODELS:
        with np.load(HERE / f"{name}_vectors.npz") as v:
            assert v["resumes"].shape[0] == len(manifest["resumes"])
            assert v["jobs"].shape[0] == len(manifest["jobs"])
            sims = v["resumes"] @ v["jobs"].T
        per_query = []
        for query_index, query in enumerate(manifest["queries"]):
            labels = dict(query["pairs"])
            ranked = sorted(labels, key=lambda job: -sims[query_index, job])
            top = [labels[job] for job in ranked[:10]]
            ideal = ndcg(sorted(labels.values(), reverse=True)[:10])
            per_query.append({"domain": query["domain"], "ndcg_at_10": ndcg(top) / ideal,
                              "good_fit_at_10": sum(label == 2 for label in top) / 10,
                              "top_grades": top})
        values[name] = per_query
    rng = np.random.default_rng(20261026)
    diffs = np.array([q["ndcg_at_10"] - b["ndcg_at_10"]
                      for b, q in zip(values["bge"], values["qwen"])])
    bootstrap = np.mean(diffs[rng.integers(0, len(diffs), (10000, len(diffs)))], axis=1)
    report = {
        "sample": {"resumes": len(manifest["resumes"]), "jobs": len(manifest["jobs"]),
                   "labeled_pairs": sum(len(q["pairs"]) for q in manifest["queries"])},
        "mean": {name: {metric: round(float(np.mean([q[metric] for q in queries])), 4)
                         for metric in ("ndcg_at_10", "good_fit_at_10")}
                 for name, queries in values.items()},
        "qwen_minus_bge_ndcg_at_10": {
            "mean": round(float(np.mean(diffs)), 4),
            "bootstrap_95_percent_interval": [round(float(x), 4) for x in np.quantile(bootstrap, [.025, .975])],
            "queries_qwen_better": int(sum(diffs > 0)),
            "queries_bge_better": int(sum(diffs < 0)),
        },
        "by_domain": {domain: {name: round(float(np.mean([q["ndcg_at_10"] for q in queries
                                                        if q["domain"] == domain])), 4)
                               for name, queries in values.items()} for domain in DOMAINS},
        "per_query": values,
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "per_query"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "bge", "qwen", "score"])
    action = parser.parse_args().action
    if action == "prepare":
        prepare()
    elif action == "score":
        score()
    else:
        embed(action)
