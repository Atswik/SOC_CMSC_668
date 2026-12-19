"""Build and search the resumable OpenJobData Qwen/Faiss index.

This module keeps source data, embedding checkpoints, the Faiss index, and the
active-index pointer separate.  The service continues to use Jobicy until an
OpenJobData build passes verification and recall checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
import time
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq
import torch

from .job_index import JobIndexError
from .schemas import CandidateProfile, JobListing, SemanticJobMatch

SOURCE_PATH = Path("data/openjobdata_jobs_100k.parquet")
INDEX_ROOT = Path("data/openjobdata_qwen_index")
ACTIVE_MANIFEST_PATH = INDEX_ROOT / "active.json"
MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
DIMENSIONS = 1024
TOKEN_LIMIT = 8192
TEXT_RECIPE_VERSION = "openjobdata-full-clean-v1"
IMAGE_DATA = re.compile(r"\[?data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+\]?")


@dataclass(frozen=True)
class BuildConfig:
    source_path: str
    source_sha256: str
    model: str = MODEL_NAME
    dimensions: int = DIMENSIONS
    token_limit: int = TOKEN_LIMIT
    text_recipe: str = TEXT_RECIPE_VERSION


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _text_hashes(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([hashlib.sha256(job_embedding_text(row).encode("utf-8")).hexdigest() for row in rows])


def build_config(source_path: Path = SOURCE_PATH) -> BuildConfig:
    if not source_path.exists():
        raise JobIndexError(f"OpenJobData source is missing: {source_path}")
    return BuildConfig(source_path=str(source_path), source_sha256=_sha256_file(source_path))


def build_id(config: BuildConfig) -> str:
    return f"{config.source_sha256[:12]}-{config.model.rsplit('/', 1)[-1]}-{config.text_recipe}"


def build_path(config: BuildConfig) -> Path:
    return INDEX_ROOT / build_id(config)


def clean_description(description: str) -> str:
    """Remove only embedded image payloads; preserve all written job text."""
    return " ".join(IMAGE_DATA.sub(" ", description).split())


def job_embedding_text(row: dict[str, Any]) -> str:
    return f"Job title: {row['title']}\nDescription: {clean_description(row['description'])}"


def profile_embedding_text(profile: CandidateProfile) -> str:
    skills = ", ".join(profile.skills)
    return f"Candidate profile: {profile.redacted_text}\nSkills: {skills}"


def _source_rows(source_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    table = pq.read_table(source_path)
    rows = table.to_pylist()
    rows.sort(key=lambda row: str(row["posting_id"]))
    if limit is not None:
        return rows[:limit]
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _checkpoint_paths(root: Path, start: int) -> tuple[Path, Path]:
    stem = f"checkpoint_{start:06d}"
    return root / "checkpoints" / f"{stem}.npz", root / "checkpoints" / f"{stem}.json"


def _checkpoint_is_valid(
    vector_path: Path,
    metadata_path: Path,
    rows: list[dict[str, Any]],
    config: BuildConfig,
) -> bool:
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["config"] != asdict(config):
            return False
        with np.load(vector_path) as checkpoint:
            ids = checkpoint["ids"].astype(str)
            vectors = checkpoint["vectors"].astype(np.float32)
            text_hashes = checkpoint["text_hashes"].astype(str)
        expected_ids = np.asarray([str(row["posting_id"]) for row in rows])
        expected_text_hashes = _text_hashes(rows)
        return (
            np.array_equal(ids, expected_ids)
            and np.array_equal(text_hashes, expected_text_hashes)
            and vectors.shape == (len(rows), config.dimensions)
            and metadata["ids_sha256"] == _sha256_array(ids)
            and metadata["text_hashes_sha256"] == _sha256_array(text_hashes)
            and metadata["vectors_sha256"] == _sha256_array(vectors)
            and np.isfinite(vectors).all()
            and np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
        )
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return False


def _require_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:  # pragma: no cover - dependency exists in the project environment
        raise JobIndexError("sentence-transformers is required to create Qwen embeddings.") from error
    return SentenceTransformer


@lru_cache(maxsize=1)
def load_qwen_model():
    SentenceTransformer = _require_sentence_transformers()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_kwargs: dict[str, Any] = {}
    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16
    try:
        model = SentenceTransformer(
            MODEL_NAME,
            cache_folder=os.environ.get("MODEL_CACHE", ".model-cache/hub"),
            local_files_only=os.environ.get("ALLOW_MODEL_DOWNLOAD") != "1",
            model_kwargs=model_kwargs,
            trust_remote_code=True,
            device=device,
        )
    except OSError as error:
        raise JobIndexError(
            "The Qwen model is not available locally. Download it before running the builder."
        ) from error
    model.max_seq_length = TOKEN_LIMIT
    return model


def _assert_within_token_limit(model, texts: list[str]) -> None:
    lengths = [len(model.tokenizer.encode(text, add_special_tokens=True)) for text in texts]
    largest = max(lengths, default=0)
    if largest > TOKEN_LIMIT:
        raise JobIndexError(
            f"A job text has {largest} tokens, above the {TOKEN_LIMIT}-token limit. No text was truncated."
        )


def _encode_jobs(model, rows: list[dict[str, Any]], batch_size: int) -> np.ndarray:
    texts = [job_embedding_text(row) for row in rows]
    _assert_within_token_limit(model, texts)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)
    if vectors.shape != (len(rows), DIMENSIONS):
        raise JobIndexError(f"Qwen returned vectors with unexpected shape {vectors.shape}.")
    return vectors


def _reusable_vectors(previous_root: Path | None, rows: list[dict[str, Any]]) -> dict[int, np.ndarray]:
    """Load verified vectors for unchanged jobs from an older build once."""
    if previous_root is None or not previous_root.exists():
        return {}
    try:
        previous_config = json.loads((previous_root / "build_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (
        previous_config.get("model") != MODEL_NAME
        or previous_config.get("dimensions") != DIMENSIONS
        or previous_config.get("token_limit") != TOKEN_LIMIT
        or previous_config.get("text_recipe") != TEXT_RECIPE_VERSION
    ):
        return {}
    wanted = {(str(row["posting_id"]), text_hash): position for position, (row, text_hash) in enumerate(zip(rows, _text_hashes(rows)))}
    reusable: dict[int, np.ndarray] = {}
    for checkpoint_path in sorted((previous_root / "checkpoints").glob("*.npz")):
        try:
            metadata = json.loads(checkpoint_path.with_suffix(".json").read_text(encoding="utf-8"))
            if metadata.get("config") != previous_config:
                continue
            with np.load(checkpoint_path) as checkpoint:
                ids = checkpoint["ids"].astype(str)
                text_hashes = checkpoint["text_hashes"].astype(str)
                vectors = checkpoint["vectors"].astype(np.float32)
            if (
                len(ids) != len(text_hashes)
                or vectors.shape != (len(ids), DIMENSIONS)
                or metadata.get("count") != len(ids)
                or metadata.get("ids_sha256") != _sha256_array(ids)
                or metadata.get("text_hashes_sha256") != _sha256_array(text_hashes)
                or metadata.get("vectors_sha256") != _sha256_array(vectors)
                or not np.isfinite(vectors).all()
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)
            ):
                continue
            for index, (posting_id, text_hash) in enumerate(zip(ids, text_hashes)):
                target = wanted.get((posting_id, text_hash))
                if target is not None:
                    reusable[target] = vectors[index]
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            continue
    return reusable


def embed(
    source_path: Path,
    limit: int,
    batch_size: int = 1,
    checkpoint_size: int = 1000,
    reuse_from: Path | None = None,
) -> dict[str, Any]:
    """Embed a stable source prefix and reuse only checks that exactly match it."""
    config = build_config(source_path)
    rows = _source_rows(source_path, limit)
    if not rows:
        raise JobIndexError("The OpenJobData source contains no rows.")
    if len(rows) != limit:
        raise JobIndexError(f"Requested {limit} jobs but the source contains only {len(rows)}.")
    root = build_path(config)
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "build_config.json", asdict(config))
    model = None
    reusable_all = _reusable_vectors(reuse_from, rows)
    if reusable_all:
        # Older checkpoints name the model but do not record its Hub commit.
        model = load_qwen_model()
        positions = sorted(reusable_all)
        sample = [positions[int(index)] for index in np.linspace(0, len(positions) - 1, min(5, len(positions)))]
        fresh = _encode_jobs(model, [rows[position] for position in sample], batch_size)
        similarities = [float(fresh[index] @ reusable_all[position]) for index, position in enumerate(sample)]
        if min(similarities) < 0.995:
            raise JobIndexError("Prior vectors disagree with the current embedding model; do not reuse this build.")
    completed = 0
    created = 0
    reused = 0
    for start in range(0, limit, checkpoint_size):
        part = rows[start : start + checkpoint_size]
        vector_path, metadata_path = _checkpoint_paths(root, start)
        if _checkpoint_is_valid(vector_path, metadata_path, part, config):
            completed += len(part)
            continue
        reused_positions = {
            position - start: reusable_all[position]
            for position in range(start, start + len(part))
            if position in reusable_all
        }
        vectors = np.empty((len(part), DIMENSIONS), dtype=np.float32)
        for position, vector in reused_positions.items():
            vectors[position] = vector
        missing_positions = [position for position in range(len(part)) if position not in reused_positions]
        if missing_positions:
            if model is None:
                model = load_qwen_model()
            encoded = _encode_jobs(model, [part[position] for position in missing_positions], batch_size)
            vectors[missing_positions] = encoded
        ids = np.asarray([str(row["posting_id"]) for row in part])
        text_hashes = _text_hashes(part)
        vector_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = vector_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, ids=ids, text_hashes=text_hashes, vectors=vectors)
        temporary.replace(vector_path)
        _write_json(
            metadata_path,
            {
                "config": asdict(config),
                "start": start,
                "count": len(part),
                "ids_sha256": _sha256_array(ids),
                "text_hashes_sha256": _sha256_array(text_hashes),
                "vectors_sha256": _sha256_array(vectors),
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        completed += len(part)
        created += len(missing_positions)
        reused += len(reused_positions)
    return {"build_path": str(root), "count": completed, "created": created, "reused": reused, "config": asdict(config)}


def load_vectors(source_path: Path, limit: int) -> tuple[BuildConfig, np.ndarray, np.ndarray]:
    config = build_config(source_path)
    rows = _source_rows(source_path, limit)
    if len(rows) != limit:
        raise JobIndexError(f"Requested {limit} jobs but the source contains only {len(rows)}.")
    ids_parts: list[np.ndarray] = []
    vector_parts: list[np.ndarray] = []
    root = build_path(config)
    for start in range(0, limit, 1000):
        part = rows[start : start + 1000]
        vector_path, metadata_path = _checkpoint_paths(root, start)
        if not _checkpoint_is_valid(vector_path, metadata_path, part, config):
            raise JobIndexError(f"Checkpoint {start} is missing or invalid. Run embed first.")
        with np.load(vector_path) as checkpoint:
            ids_parts.append(checkpoint["ids"].astype(str))
            vector_parts.append(checkpoint["vectors"].astype(np.float32))
    ids = np.concatenate(ids_parts)
    vectors = np.vstack(vector_parts)
    return config, ids, vectors


def _require_faiss():
    try:
        import faiss
    except ImportError as error:
        raise JobIndexError(
            "faiss-cpu is required to build and query the centroid index. Install it in the project environment."
        ) from error
    # Current macOS/Apple Silicon wheels can crash in multi-threaded IVF work.
    # One search/build thread is stable and is enough for this local service.
    faiss.omp_set_num_threads(1)
    return faiss


def _set_nprobe(index, nprobe: int, nlist: int, faiss) -> None:
    """Set IVF probes through wrappers such as IndexIDMap2."""
    faiss.extract_index_ivf(index).nprobe = min(nprobe, nlist)


def _assign_groups(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Assign vectors in bounded blocks so a million-job build stays memory-safe."""
    groups = np.empty(len(vectors), dtype=np.uint16)
    for start in range(0, len(vectors), 10_000):
        end = min(start + 10_000, len(vectors))
        groups[start:end] = np.argmax(vectors[start:end] @ centroids.T, axis=1)
    return groups


def _ivf_rank(
    vectors: np.ndarray, centroids: np.ndarray, groups: np.ndarray, query: np.ndarray, nprobe: int, limit: int,
    grouped: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Search centroid groups first, then score only their individual job vectors."""
    nearest_groups = np.argsort(-(centroids @ query))[:nprobe]
    if grouped is None:
        candidates = np.flatnonzero(np.isin(groups, nearest_groups))
        scores = vectors[candidates] @ query
    else:
        ordered_vectors, order, offsets = grouped
        candidates = np.concatenate([order[offsets[group]:offsets[group + 1]] for group in nearest_groups])
        selected_vectors = np.concatenate(
            [ordered_vectors[offsets[group]:offsets[group + 1]] for group in nearest_groups]
        )
        scores = selected_vectors @ query
    best = np.argsort(-scores)[:limit]
    return candidates[best], scores[best]


def _grouped_search_data(
    vectors: np.ndarray, groups: np.ndarray, nlist: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # ponytail: this in-memory copy is 4 GB per million jobs; use a sorted disk array if RAM becomes tight.
    order = np.argsort(groups, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(groups, minlength=nlist))]
    return np.asarray(vectors[order]), order, offsets


def build_faiss_index(source_path: Path, limit: int, nlist: int = 256) -> dict[str, Any]:
    """Train IVF centroids and add every normalized job vector with its posting ID mapping."""
    config, ids, vectors = load_vectors(source_path, limit)
    if len(vectors) < nlist:
        raise JobIndexError(f"Need at least {nlist} vectors to create {nlist} centroid groups.")
    faiss = _require_faiss()
    base = faiss.IndexIVFFlat(faiss.IndexFlatIP(DIMENSIONS), DIMENSIONS, nlist, faiss.METRIC_INNER_PRODUCT)
    # Stable evenly spaced training rows cover the whole sorted source without random drift.
    train_positions = np.linspace(0, len(vectors) - 1, min(len(vectors), max(nlist * 40, 10000)), dtype=int)
    base.train(vectors[train_positions])
    index = faiss.IndexIDMap2(base)
    vector_ids = np.arange(len(ids), dtype=np.int64)
    index.add_with_ids(vectors, vector_ids)
    root = build_path(config)
    index_path = root / f"ivf_flat_{limit}_{nlist}.faiss"
    faiss.write_index(index, str(index_path))
    ids_path = root / f"ids_{limit}.npy"
    np.save(ids_path, ids)
    vectors_path = root / f"vectors_{limit}.npy"
    centroids_path = root / f"centroids_{limit}_{nlist}.npy"
    groups_path = root / f"groups_{limit}_{nlist}.npy"
    centroids = base.quantizer.reconstruct_n(0, nlist).astype(np.float32)
    groups = _assign_groups(vectors, centroids)
    np.save(vectors_path, vectors)
    np.save(centroids_path, centroids)
    np.save(groups_path, groups)
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": asdict(config),
        "count": int(len(ids)),
        "dimensions": DIMENSIONS,
        "nlist": nlist,
        "metric": "inner_product_on_normalized_vectors",
        "index_path": str(index_path),
        "ids_path": str(ids_path),
        "vectors_path": str(vectors_path),
        "centroids_path": str(centroids_path),
        "groups_path": str(groups_path),
        "ids_sha256": _sha256_array(ids),
        "vectors_sha256": _sha256_array(vectors),
        "centroids_sha256": _sha256_array(centroids),
        "groups_sha256": _sha256_array(groups),
    }
    _write_json(root / f"ivf_flat_{limit}_{nlist}.json", manifest)
    return manifest


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise JobIndexError(f"Index manifest could not be read: {path}") from error


def _validate_index_manifest(manifest: dict[str, Any]) -> None:
    required = {"config", "count", "dimensions", "nlist", "index_path", "ids_path", "ids_sha256"}
    if not required.issubset(manifest):
        raise JobIndexError("The IVF manifest is incomplete.")
    if manifest["dimensions"] != DIMENSIONS:
        raise JobIndexError("The IVF index has an unexpected vector dimension.")
    ids_path = Path(manifest["ids_path"])
    if not Path(manifest["index_path"]).exists() or not ids_path.exists():
        raise JobIndexError("The IVF index files are missing.")
    ids = np.load(ids_path).astype(str)
    if len(ids) != manifest["count"] or _sha256_array(ids) != manifest["ids_sha256"]:
        raise JobIndexError("The IVF ID mapping is invalid.")


def _load_service_assets(manifest: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    required = {"vectors_path", "centroids_path", "groups_path", "centroids_sha256", "groups_sha256"}
    if not required.issubset(manifest):
        raise JobIndexError("The IVF index has no materialized service vectors.")
    try:
        vectors = np.load(manifest["vectors_path"], mmap_mode="r")
        centroids = np.load(manifest["centroids_path"])
        groups = np.load(manifest["groups_path"], mmap_mode="r")
    except (OSError, ValueError) as error:
        raise JobIndexError("The materialized IVF search files are missing.") from error
    if (
        vectors.shape != (manifest["count"], DIMENSIONS)
        or centroids.shape != (manifest["nlist"], DIMENSIONS)
        or groups.shape != (manifest["count"],)
        or _sha256_array(centroids) != manifest["centroids_sha256"]
        or _sha256_array(groups) != manifest["groups_sha256"]
    ):
        raise JobIndexError("The materialized IVF search files are invalid.")
    return vectors, centroids, groups


def make_benchmark_queries(source_path: Path, limit: int, count: int = 100) -> Path:
    """Freeze retrieval queries for ANN recall testing, independent of the live request path."""
    rows = _source_rows(source_path, limit)
    if len(rows) < count:
        raise JobIndexError(f"Need {count} indexed jobs to freeze benchmark queries.")
    positions = np.linspace(0, len(rows) - 1, count, dtype=int)
    root = build_path(build_config(source_path))
    path = root / f"benchmark_queries_{limit}_{count}.jsonl"
    lines = []
    for position in positions:
        row = rows[int(position)]
        # This tests approximate-search recall. It is not a claim about human relevance.
        description = clean_description(row["description"])
        lines.append(json.dumps({"id": str(row["posting_id"]), "query": f"Candidate profile: {row['title']}\nExperience: {description}"}))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _encode_queries(query_path: Path, batch_size: int = 1) -> np.ndarray:
    rows = [json.loads(line) for line in query_path.read_text(encoding="utf-8").splitlines() if line]
    texts = [row["query"] for row in rows]
    model = load_qwen_model()
    _assert_within_token_limit(model, texts)
    return model.encode(
        texts,
        batch_size=batch_size,
        prompt_name="query",
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype(np.float32)


def benchmark_ivf(manifest_path: Path, source_path: Path, limit: int, nprobes: list[int]) -> dict[str, Any]:
    """Select the smallest nprobe with mean Recall@10 of at least 95 percent."""
    manifest = _load_manifest(manifest_path)
    _validate_index_manifest(manifest)
    config, _ids, vectors = load_vectors(source_path, limit)
    if manifest["config"] != asdict(config):
        raise JobIndexError("The IVF index and checkpoint source configuration do not match.")
    query_path = make_benchmark_queries(source_path, limit)
    embedding_start = time.perf_counter()
    queries = _encode_queries(query_path)
    embedding_ms = (time.perf_counter() - embedding_start) * 1000
    exact_start = time.perf_counter()
    exact = np.argsort(-(queries @ vectors.T), axis=1)[:, :10]
    exact_ms = (time.perf_counter() - exact_start) * 1000
    service_vectors, centroids, groups = _load_service_assets(manifest)
    if not np.array_equal(vectors, service_vectors):
        raise JobIndexError("The materialized vectors do not match the verified checkpoints.")
    results = []
    selected = None
    for nprobe in sorted({probe for probe in nprobes if 1 <= probe <= manifest["nlist"]} | {manifest["nlist"]}):
        start = time.perf_counter()
        found = np.vstack([_ivf_rank(service_vectors, centroids, groups, query, nprobe, 10)[0] for query in queries])
        elapsed_ms = (time.perf_counter() - start) * 1000
        recalls = [len(set(expected).intersection(actual[actual >= 0])) / 10 for expected, actual in zip(exact, found)]
        mean_recall = float(np.mean(recalls))
        result = {"nprobe": int(nprobe), "mean_recall_at_10": mean_recall, "search_ms": elapsed_ms}
        results.append(result)
        if selected is None and mean_recall >= 0.95:
            selected = result
    if selected is None:
        raise JobIndexError("No tested nprobe reached 95% mean Recall@10. Test more centroid groups.")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "query_count": len(queries),
        "query_file": str(query_path),
        "qwen_query_embedding_ms": embedding_ms,
        "qwen_query_embedding_ms_per_query": embedding_ms / len(queries),
        "exact_full_scan_ms": exact_ms,
        "results": results,
        "selected": selected,
        "index_manifest": str(manifest_path),
    }
    report_path = manifest_path.with_name(manifest_path.stem + "_benchmark.json")
    _write_json(report_path, report)
    return report


def measure_active_latency(profile_path: Path) -> dict[str, Any]:
    """Measure local Qwen query embedding and IVF search as separate operations."""
    try:
        cases = json.loads(profile_path.read_text(encoding="utf-8"))
        profile = CandidateProfile.model_validate(cases[0])
    except (OSError, json.JSONDecodeError, IndexError, TypeError, ValueError) as error:
        raise JobIndexError("The profile file must contain at least one CandidateProfile JSON object.") from error
    loaded = load_active_index()
    if loaded is None:
        raise JobIndexError("No verified OpenJobData index is active.")
    vectors, centroids, groups, _ids, manifest, grouped = loaded
    model = load_qwen_model()
    text = profile_embedding_text(profile)
    _assert_within_token_limit(model, [text])
    embedding_start = time.perf_counter()
    vector = model.encode(text, prompt_name="query", normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    embedding_ms = (time.perf_counter() - embedding_start) * 1000
    search_start = time.perf_counter()
    _positions, _scores = _ivf_rank(vectors, centroids, groups, vector, manifest["nprobe"], 10, grouped)
    search_ms = (time.perf_counter() - search_start) * 1000
    return {
        "profile_file": str(profile_path),
        "index_count": manifest["count"],
        "nprobe": manifest["nprobe"],
        "qwen_resume_embedding_ms": embedding_ms,
        "ivf_search_ms": search_ms,
        "result_count": int(len(_positions)),
    }


def activate(manifest_path: Path, benchmark_path: Path, source_path: Path) -> dict[str, Any]:
    manifest = _load_manifest(manifest_path)
    _validate_index_manifest(manifest)
    _load_service_assets(manifest)
    benchmark = _load_manifest(benchmark_path)
    selected = benchmark.get("selected", {})
    if benchmark.get("query_count", 0) < 100 or selected.get("mean_recall_at_10", 0) < 0.95:
        raise JobIndexError("The IVF index did not pass the required 100-query, 95% Recall@10 check.")
    if not source_path.exists() or _sha256_file(source_path) != manifest["config"]["source_sha256"]:
        raise JobIndexError("The local source Parquet file does not match the index source checksum.")
    active = dict(manifest)
    active["config"] = dict(manifest["config"])
    active["config"]["source_path"] = str(source_path)
    active["nprobe"] = selected["nprobe"]
    active["benchmark_path"] = str(benchmark_path)
    active["activated_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(ACTIVE_MANIFEST_PATH, active)
    load_active_index.cache_clear()
    return active


@lru_cache(maxsize=1)
def load_active_index() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any],
    tuple[np.ndarray, np.ndarray, np.ndarray],
] | None:
    """Load the verified index once per running service process."""
    if not ACTIVE_MANIFEST_PATH.exists():
        return None
    manifest = _load_manifest(ACTIVE_MANIFEST_PATH)
    _validate_index_manifest(manifest)
    try:
        vectors, centroids, groups = _load_service_assets(manifest)
    except JobIndexError:
        return None
    ids = np.load(manifest["ids_path"]).astype(str)
    grouped = _grouped_search_data(vectors, groups, manifest["nlist"])
    return vectors, centroids, groups, ids, manifest, grouped


def _jobs_for_ids(source_path: Path, requested_ids: list[str]) -> dict[str, JobListing]:
    if not requested_ids:
        return {}
    placeholders = ", ".join("?" for _ in requested_ids)
    query = f"""
        SELECT posting_id, company, title, country, location_city, location_region,
               workplace_type, apply_url, last_seen_at, description
        FROM read_parquet(?) WHERE CAST(posting_id AS VARCHAR) IN ({placeholders})
    """
    connection = duckdb.connect(":memory:")
    try:
        records = connection.execute(query, [str(source_path), *requested_ids]).fetchall()
    finally:
        connection.close()
    jobs: dict[str, JobListing] = {}
    for posting_id, company, title, country, city, region, workplace, apply_url, seen, description in records:
        location = ", ".join(str(item) for item in (city, region, country) if item) or "Not specified"
        jobs[str(posting_id)] = JobListing(
            id=str(posting_id), source="OpenJobData", title=title or "Untitled role", company=company or "Unknown company",
            location=location, industries=[], job_types=[workplace] if workplace else [],
            description=clean_description(description or "No description provided."), source_url=apply_url or "", published_at=str(seen) if seen else None,
        )
    return jobs


def active_semantic_search(profile: CandidateProfile, limit: int) -> list[SemanticJobMatch] | None:
    loaded = load_active_index()
    if loaded is None:
        return None
    vectors, centroids, groups, ids, manifest, grouped = loaded
    model = load_qwen_model()
    query = profile_embedding_text(profile)
    _assert_within_token_limit(model, [query])
    embed_start = time.perf_counter()
    vector = model.encode(query, prompt_name="query", normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    embedding_ms = (time.perf_counter() - embed_start) * 1000
    search_start = time.perf_counter()
    positions, scores = _ivf_rank(vectors, centroids, groups, vector, manifest["nprobe"], limit, grouped)
    search_ms = (time.perf_counter() - search_start) * 1000
    posting_ids = [ids[position] for position in positions if position >= 0]
    jobs = _jobs_for_ids(Path(manifest["config"]["source_path"]), posting_ids)
    matches = []
    for posting_id, score in zip(posting_ids, scores):
        job = jobs.get(str(posting_id))
        if job:
            matches.append(SemanticJobMatch(job=job, semantic_score=float(score)))
    # Expose timing in server logs without changing the established response schema.
    print(json.dumps({"event": "openjobdata_recommend", "embedding_ms": round(embedding_ms, 2), "search_ms": round(search_ms, 2)}))
    return matches


def _main() -> None:
    parser = argparse.ArgumentParser(description="Build a resumable Qwen/OpenJobData Faiss IVF index.")
    parser.add_argument("command", choices=["embed", "build", "benchmark", "activate", "latency"])
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--nlist", type=int, default=256)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--profile", type=Path, default=Path("evaluation/profiles.json"))
    parser.add_argument("--reuse-from", type=Path)
    parser.add_argument("--allow-model-download", action="store_true")
    arguments = parser.parse_args()
    if arguments.allow_model_download:
        os.environ["ALLOW_MODEL_DOWNLOAD"] = "1"
    if arguments.command == "embed":
        output = embed(arguments.source, arguments.limit, arguments.batch_size, reuse_from=arguments.reuse_from)
    elif arguments.command == "build":
        output = build_faiss_index(arguments.source, arguments.limit, arguments.nlist)
    elif arguments.command == "benchmark":
        manifest = arguments.manifest or build_path(build_config(arguments.source)) / f"ivf_flat_{arguments.limit}_{arguments.nlist}.json"
        output = benchmark_ivf(manifest, arguments.source, arguments.limit, [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024])
    elif arguments.command == "activate":
        if not arguments.manifest or not arguments.benchmark:
            raise SystemExit("activate requires --manifest and --benchmark")
        output = activate(arguments.manifest, arguments.benchmark, arguments.source)
    else:
        output = measure_active_latency(arguments.profile)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
