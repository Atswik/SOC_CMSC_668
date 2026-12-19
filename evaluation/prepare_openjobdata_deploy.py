"""Relink a Colab-built index to downloaded files on this Mac."""

import argparse
import json
from pathlib import Path

from app.openjobdata_index import _sha256_array, _sha256_file
import numpy as np
import pyarrow.parquet as pq


def prepare(source: Path, manifest_path: Path, benchmark_path: Path, assets: Path) -> tuple[Path, Path]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    if _sha256_file(source) != manifest["config"]["source_sha256"]:
        raise ValueError("The downloaded source does not match the index source hash")
    if pq.ParquetFile(source).metadata.num_rows < manifest["count"]:
        raise ValueError("The downloaded source has fewer rows than the index")
    if benchmark.get("query_count", 0) < 100 or benchmark.get("selected", {}).get("mean_recall_at_10", 0) < 0.95:
        raise ValueError("The benchmark did not pass the required recall check")
    for key in ("index_path", "ids_path", "vectors_path", "centroids_path", "groups_path"):
        local_path = assets / Path(manifest[key]).name
        if not local_path.is_file():
            raise FileNotFoundError(f"Missing downloaded index asset: {local_path}")
        manifest[key] = str(local_path)
    for key, hash_key in (("ids_path", "ids_sha256"), ("vectors_path", "vectors_sha256"),
                          ("centroids_path", "centroids_sha256"), ("groups_path", "groups_sha256")):
        array = np.load(manifest[key], mmap_mode="r")
        if _sha256_array(array) != manifest[hash_key]:
            raise ValueError(f"Downloaded asset failed its checksum: {manifest[key]}")
    local_manifest = assets / (manifest_path.stem + "_local.json")
    local_benchmark = assets / (benchmark_path.stem + "_local.json")
    if local_manifest.exists() or local_benchmark.exists():
        raise FileExistsError("Local deployment files already exist; inspect them before replacing")
    benchmark["index_manifest"] = str(local_manifest)
    local_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    local_benchmark.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    return local_manifest, local_benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    paths = prepare(args.source, args.manifest, args.benchmark, args.assets)
    print(json.dumps({"manifest": str(paths[0]), "benchmark": str(paths[1])}, indent=2))
