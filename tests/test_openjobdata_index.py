from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from app import openjobdata_index as openjobdata
from app.openjobdata_index import (
    BuildConfig,
    _checkpoint_is_valid,
    _checkpoint_paths,
    _grouped_search_data,
    _sha256_array,
    _set_nprobe,
    _ivf_rank,
    _reusable_vectors,
    activate,
    build_config,
    build_faiss_index,
    build_path,
    clean_description,
    job_embedding_text,
)


def test_full_recipe_keeps_written_job_text_and_removes_embedded_image() -> None:
    row = {"title": "Backend Engineer", "description": "Build APIs [data:image/png;base64,AAAA] Need Python."}
    text = job_embedding_text(row)
    assert "Build APIs" in text
    assert "Need Python" in text
    assert "base64" not in text


def test_ivf_rank_scores_only_vectors_in_the_nearest_centroid_group() -> None:
    vectors = np.zeros((3, 1024), dtype=np.float32)
    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0
    vectors[2, 1] = 0.9
    centroids = np.zeros((2, 1024), dtype=np.float32)
    centroids[0, 0] = 1.0
    centroids[1, 1] = 1.0
    groups = np.asarray([0, 1, 1], dtype=np.uint16)
    query = np.zeros(1024, dtype=np.float32)
    query[0] = 1.0
    positions, scores = _ivf_rank(vectors, centroids, groups, query, nprobe=1, limit=10)
    assert positions.tolist() == [0]
    assert scores.tolist() == [1.0]
    grouped_positions, grouped_scores = _ivf_rank(
        vectors, centroids, groups, query, nprobe=1, limit=10,
        grouped=_grouped_search_data(vectors, groups, len(centroids)),
    )
    assert np.array_equal(grouped_positions, positions)
    assert np.array_equal(grouped_scores, scores)


def test_checkpoint_validation_requires_matching_configuration_and_checksums(tmp_path: Path) -> None:
    rows = [
        {"posting_id": "2", "title": "Role 2", "description": "Work 2."},
        {"posting_id": "7", "title": "Role 7", "description": "Work 7."},
    ]
    config = BuildConfig(source_path="source.parquet", source_sha256="source-hash")
    root = tmp_path / "index"
    vector_path, metadata_path = _checkpoint_paths(root, 0)
    vector_path.parent.mkdir(parents=True)
    ids = np.asarray(["2", "7"])
    text_hashes = np.asarray([__import__("hashlib").sha256(job_embedding_text(row).encode()).hexdigest() for row in rows])
    vectors = np.zeros((2, 1024), dtype=np.float32)
    vectors[:, 0] = 1
    np.savez_compressed(vector_path, ids=ids, text_hashes=text_hashes, vectors=vectors)
    metadata_path.write_text(
        __import__("json").dumps(
            {"config": config.__dict__, "ids_sha256": _sha256_array(ids), "text_hashes_sha256": _sha256_array(text_hashes), "vectors_sha256": _sha256_array(vectors)}
        )
    )
    assert _checkpoint_is_valid(vector_path, metadata_path, rows, config)
    metadata_path.write_text("{}")
    assert not _checkpoint_is_valid(vector_path, metadata_path, rows, config)


def test_reuse_accepts_only_unchanged_jobs_from_verified_checkpoint(tmp_path: Path) -> None:
    import json
    from dataclasses import asdict

    rows = [
        {"posting_id": "1", "title": "Engineer", "description": "Build APIs."},
        {"posting_id": "2", "title": "Analyst", "description": "Analyze data."},
    ]
    config = BuildConfig(source_path="old.parquet", source_sha256="old-source")
    root = tmp_path / "previous"
    root.mkdir()
    (root / "build_config.json").write_text(json.dumps(asdict(config)))
    vector_path, metadata_path = _checkpoint_paths(root, 0)
    vector_path.parent.mkdir()
    ids = np.asarray(["1", "2"])
    hashes = openjobdata._text_hashes(rows)
    vectors = np.zeros((2, 1024), dtype=np.float32)
    vectors[:, 0] = 1
    np.savez_compressed(vector_path, ids=ids, text_hashes=hashes, vectors=vectors)
    metadata = {
        "config": asdict(config), "count": 2,
        "ids_sha256": _sha256_array(ids),
        "text_hashes_sha256": _sha256_array(hashes),
        "vectors_sha256": _sha256_array(vectors),
    }
    metadata_path.write_text(json.dumps(metadata))
    current_rows = [rows[0], {**rows[1], "description": "A changed job."}]
    assert list(_reusable_vectors(root, current_rows)) == [0]
    metadata["vectors_sha256"] = "incorrect"
    metadata_path.write_text(json.dumps(metadata))
    assert _reusable_vectors(root, current_rows) == {}


def test_faiss_builds_centroid_index_from_verified_checkpoints(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "jobs.parquet"
    rows = [{"posting_id": str(number), "title": f"Role {number}", "description": "Work."} for number in range(300)]
    pq.write_table(pa.Table.from_pylist(rows), source)
    monkeypatch.setattr(openjobdata, "INDEX_ROOT", tmp_path / "index-root")
    config = build_config(source)
    root = build_path(config)
    vector_path, metadata_path = _checkpoint_paths(root, 0)
    vector_path.parent.mkdir(parents=True)
    ids = np.asarray(sorted(str(number) for number in range(300)))
    source_rows = sorted(rows, key=lambda row: row["posting_id"])
    text_hashes = np.asarray([__import__("hashlib").sha256(job_embedding_text(row).encode()).hexdigest() for row in source_rows])
    vectors = np.random.default_rng(7).normal(size=(300, 1024)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    np.savez_compressed(vector_path, ids=ids, text_hashes=text_hashes, vectors=vectors)
    metadata_path.write_text(
        __import__("json").dumps(
                {"config": config.__dict__, "ids_sha256": _sha256_array(ids), "text_hashes_sha256": _sha256_array(text_hashes), "vectors_sha256": _sha256_array(vectors)}
        )
    )
    manifest = build_faiss_index(source, 300, nlist=4)
    assert Path(manifest["index_path"]).exists()
    assert manifest["count"] == 300
    assert manifest["nlist"] == 4
    faiss = openjobdata._require_faiss()
    index = faiss.read_index(manifest["index_path"])
    _set_nprobe(index, 9, 4, faiss)
    assert faiss.extract_index_ivf(index).nprobe == 4
    benchmark = root / "benchmark.json"
    benchmark.write_text('{"query_count": 100, "selected": {"nprobe": 2, "mean_recall_at_10": 0.95}}')
    monkeypatch.setattr(openjobdata, "ACTIVE_MANIFEST_PATH", tmp_path / "active.json")
    active = activate(root / "ivf_flat_300_4.json", benchmark, source)
    assert active["config"]["source_path"] == str(source)
