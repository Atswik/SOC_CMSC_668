"""Count usable jobs in one pinned OpenJobData active snapshot."""

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

import pyarrow.parquet as parquet
import requests
from huggingface_hub import HfFileSystem

from openjobdata_pilot import nonempty, usable_url


DATASET = "scholarweave/Jobs-Dataset-v2"
REVISION = "474bfd8df4345481de3bc7a091c799324c2d0e9f"
MANIFEST_PATH = "data/manifests/current.json"
COLUMNS = ["posting_id", "title", "apply_url", "description_plain", "last_seen_at"]


def qualifies(row, cutoff, as_of):
    description = row["description_plain"] or ""
    seen_at = row["last_seen_at"]
    if seen_at and seen_at.tzinfo is None:
        seen_at = seen_at.replace(tzinfo=timezone.utc)
    checks = {
        "posting_id": nonempty(row["posting_id"]),
        "title": nonempty(row["title"]),
        "url": usable_url(row["apply_url"]),
        "description_300_plus": len(description.strip()) >= 300,
        "seen_within_7_days": bool(seen_at and cutoff <= seen_at <= as_of),
    }
    return checks


def main():
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{MANIFEST_PATH}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    manifest = response.json()
    if manifest["schema_version"] != "2.0.0":
        raise RuntimeError("Unexpected schema version")
    as_of = datetime.fromisoformat(manifest["active"]["as_of"])
    cutoff = as_of - timedelta(days=7)
    shards = manifest["active"]["minimal"]["shards"]
    fs = HfFileSystem()
    counts = Counter()
    unique_eligible_ids = set()

    for index, shard in enumerate(sorted(shards.values(), key=lambda item: item["path"]), 1):
        path = f"datasets/{DATASET}@{REVISION}/{shard['path']}"
        with fs.open(path, "rb") as file:
            reader = parquet.ParquetFile(file)
            counts["rows"] += reader.metadata.num_rows
            for batch in reader.iter_batches(batch_size=4096, columns=COLUMNS):
                for row in batch.to_pylist():
                    checks = qualifies(row, cutoff, as_of)
                    counts.update(checks)
                    if all(checks.values()):
                        counts["eligible_rows"] += 1
                        unique_eligible_ids.add(row["posting_id"])
        if index % 8 == 0 or index == len(shards):
            print(f"scanned {index}/{len(shards)} shards", file=sys.stderr, flush=True)

    if counts["rows"] != manifest["totals"]["active_jobs"]:
        raise RuntimeError("Parquet row count does not match pinned manifest")
    report = {
        "dataset": DATASET,
        "revision": REVISION,
        "manifest_sha256": hashlib.sha256(response.content).hexdigest(),
        "active_as_of": manifest["active"]["as_of"],
        "shards": len(shards),
        "snapshot_bytes": sum(shard["bytes"] for shard in shards.values()),
        "counts": dict(counts),
        "unique_eligible_posting_ids": len(unique_eligible_ids),
        "definition": "nonempty ID and title; HTTP(S) URL; description >=300 stripped characters; last_seen_at within seven days of snapshot",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    now = datetime(2026, 10, 22, tzinfo=timezone.utc)
    sample = {"posting_id": "id", "title": "Role", "apply_url": "https://example.org/apply", "description_plain": "x" * 300, "last_seen_at": now}
    assert all(qualifies(sample, now - timedelta(days=7), now).values())
    sample["description_plain"] = "x" * 299
    assert not qualifies(sample, now - timedelta(days=7), now)["description_300_plus"]
    main()
