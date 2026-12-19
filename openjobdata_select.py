"""Select a stable set of usable jobs from one pinned OpenJobData snapshot."""

import argparse
import hashlib
import heapq
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import pyarrow as pa
import pyarrow.parquet as parquet
import requests
from huggingface_hub import HfApi, HfFileSystem

from app.jobs import clean_job_description
from openjobdata_full_audit import DATASET, REVISION, MANIFEST_PATH, qualifies
from openjobdata_pilot import nonempty


TARGET = 100_000
COLUMNS = [
    "posting_id", "company_id", "title", "country", "location_city",
    "location_region", "workplace_type", "apply_url", "description_plain",
    "last_seen_at",
]
TRACKING_PARAMETERS = {"fbclid", "gclid", "igshid", "mc_cid", "mc_eid"}
ENGLISH_FUNCTION_WORDS = frozenset(
    "the and of for with you we our your will are this that be from by which "
    "when while their they them its would should must".split()
)


def normalized_text(value):
    return " ".join((value or "").casefold().split())


def canonical_url(value):
    parsed = urlsplit(value)
    host = (parsed.hostname or "").lower()
    path = parsed.path.rstrip("/") or "/"
    if host == "jobs.ashbyhq.com" and path.endswith("/application"):
        path = path.removesuffix("/application")
    if host == "jobs.lever.co" and path.endswith("/apply"):
        path = path.removesuffix("/apply")
    query = sorted(
        (key, item)
        for key, item in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_PARAMETERS
    )
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, urlencode(query), ""))


def role_key(row):
    if row["company_id"] is None:
        return None
    fields = (
        str(row["company_id"]), normalized_text(row["title"]),
        normalized_text(row["country"]), normalized_text(row["location_city"]),
        normalized_text(row["location_region"]), normalized_text(row["workplace_type"]),
    )
    return hashlib.sha256("\x1f".join(fields).encode()).digest()[:16]


def content_key(row, role):
    if role is None:
        return None
    description = re.sub(r"\s+", " ", row["description_plain"].casefold()).strip()
    return hashlib.sha256(role + description.encode()).digest()[:16]


def quality_issue(description):
    """Return a conservative reason to skip weak English retrieval text."""
    words = re.findall(r"[A-Za-z]+", description[:6000].casefold())
    if len(description) < 300 or len(words) < 80:
        return "short_after_cleaning"
    if sum(word in ENGLISH_FUNCTION_WORDS for word in words) / len(words) < 0.045:
        return "language_uncertain"
    return None


def output_paths(target: int, output_dir: Path) -> tuple[Path, Path, Path]:
    suffix = f"{target // 1000}k" if target % 1000 == 0 else str(target)
    report_name = "openjobdata_dedup_report.json" if target == 100_000 and output_dir == Path("data") else f"openjobdata_dedup_report_{suffix}.json"
    return (
        output_dir / f"openjobdata_candidates_{suffix}.jsonl",
        output_dir / f"openjobdata_jobs_{suffix}.parquet",
        output_dir / report_name,
    )


def main(target: int = TARGET, revision: str = REVISION, output_dir: Path = Path("data")):
    if target < 1:
        raise ValueError("Target must be positive")
    output, jobs_output, report_path = output_paths(target, output_dir)
    if output.exists() or jobs_output.exists() or report_path.exists():
        raise FileExistsError("Selection output already exists; preserve it or choose new paths")
    manifest_url = f"https://huggingface.co/datasets/{DATASET}/resolve/{revision}/{MANIFEST_PATH}"
    response = requests.get(manifest_url, timeout=30)
    response.raise_for_status()
    manifest = response.json()
    manifest_hash = hashlib.sha256(response.content).hexdigest()
    if revision == REVISION and manifest_hash != "ffba1d6890218f9ff6ee793ac2e645c39518a06769fd8cc9c24c4713b2cac446":
        raise RuntimeError("Pinned manifest differs from the audited snapshot")
    if manifest.get("schema_version") != "2.0.0":
        raise RuntimeError("Unexpected OpenJobData manifest schema")
    as_of = datetime.fromisoformat(manifest["active"]["as_of"])
    cutoff = as_of - timedelta(days=7)
    shards = sorted(manifest["active"]["minimal"]["shards"].values(), key=lambda item: item["path"])
    print(
        f"Pinned snapshot {revision[:12]}: loading {len(manifest['companies'])} company files, then scanning {len(shards)} job shards",
        file=sys.stderr, flush=True,
    )
    fs = HfFileSystem()
    company_names = {}
    for company_index, company_path in enumerate(manifest["companies"], 1):
        print(f"loading company file {company_index}/{len(manifest['companies'])}", file=sys.stderr, flush=True)
        path = f"datasets/{DATASET}@{revision}/{company_path}"
        with fs.open(path, "rb") as file:
            reader = parquet.ParquetFile(file)
            for batch in reader.iter_batches(batch_size=4096, columns=["id", "name"]):
                company_names.update(
                    (row["id"], row["name"].strip())
                    for row in batch.to_pylist()
                    if nonempty(row["name"])
                )

    seen_ids = set()
    seen_urls = set()
    seen_content = set()
    seen_roles = set()
    counts = Counter()
    selected = []

    print("company files loaded; starting job-shard scan", file=sys.stderr, flush=True)
    for index, shard in enumerate(shards, 1):
        path = f"datasets/{DATASET}@{revision}/{shard['path']}"
        with fs.open(path, "rb") as file:
            reader = parquet.ParquetFile(file)
            counts["rows"] += reader.metadata.num_rows
            for batch in reader.iter_batches(batch_size=4096, columns=COLUMNS):
                for row in batch.to_pylist():
                    if not all(qualifies(row, cutoff, as_of).values()):
                        continue
                    counts["eligible"] += 1
                    job_id = row["posting_id"]
                    if job_id in seen_ids:
                        counts["duplicate_id"] += 1
                        continue
                    seen_ids.add(job_id)
                    url = canonical_url(row["apply_url"])
                    if url in seen_urls:
                        counts["duplicate_url"] += 1
                        continue
                    seen_urls.add(url)

                    role = role_key(row)
                    content = content_key(row, role)
                    if content is not None:
                        if content in seen_content:
                            counts["same_role_same_description_different_url_kept"] += 1
                        elif role in seen_roles:
                            counts["same_role_different_description_kept"] += 1
                        seen_content.add(content)
                    if role is not None:
                        seen_roles.add(role)
                    counts["retained"] += 1
                    company = company_names.get(row["company_id"])
                    if not company:
                        counts["missing_company_name"] += 1
                        continue
                    counts["retained_with_company_name"] += 1
                    description = clean_job_description(row["description_plain"])
                    issue = quality_issue(description)
                    if issue:
                        counts[issue] += 1
                        continue
                    counts["retained_after_quality_screen"] += 1

                    priority = int.from_bytes(hashlib.sha256(job_id.encode()).digest()[:8], "big")
                    record = {
                        "posting_id": job_id,
                        "company_id": row["company_id"],
                        "company": company,
                        "title": row["title"],
                        "country": row["country"],
                        "location_city": row["location_city"],
                        "location_region": row["location_region"],
                        "workplace_type": row["workplace_type"],
                        "apply_url": row["apply_url"],
                        "last_seen_at": row["last_seen_at"].isoformat(),
                    }
                    entry = (-priority, job_id, record, description)
                    if len(selected) < target:
                        heapq.heappush(selected, entry)
                    elif entry > selected[0]:
                        heapq.heapreplace(selected, entry)
        if index % 8 == 0 or index == len(shards):
            print(f"processed {index}/{len(shards)} shards", file=sys.stderr, flush=True)

    if counts["rows"] != manifest["totals"]["active_jobs"]:
        raise RuntimeError("Row count differs from the pinned manifest")
    if revision == REVISION and counts["eligible"] != 829_904:
        raise RuntimeError("Eligibility count differs from the full audit")
    if len(selected) != target:
        raise RuntimeError(f"Only {len(selected)} usable jobs found; requested {target}")
    ordered = sorted(selected, key=lambda item: (-item[0], item[1]))
    output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        for _, _, record, _ in ordered:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    schema = pa.schema([
        ("posting_id", pa.string()), ("company_id", pa.int64()),
        ("company", pa.string()), ("title", pa.string()),
        ("country", pa.string()), ("location_city", pa.string()),
        ("location_region", pa.string()), ("workplace_type", pa.string()),
        ("apply_url", pa.string()), ("last_seen_at", pa.string()),
        ("description", pa.string()),
    ])
    with parquet.ParquetWriter(jobs_output, schema=schema, compression="zstd") as writer:
        for start in range(0, len(ordered), 5000):
            rows = [dict(record, description=description) for _, _, record, description in ordered[start:start + 5000]]
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))

    with jobs_output.open("rb") as jobs_file:
        jobs_sha256 = hashlib.file_digest(jobs_file, "sha256").hexdigest()
    report = {
        "dataset": DATASET,
        "revision": revision,
        "manifest_sha256": manifest_hash,
        "active_as_of": manifest["active"]["as_of"],
        "selection_rule": f"{target:,} smallest first-8-byte SHA-256 ranks of retained posting IDs",
        "quality_rule": "cleaned text >=300 chars and >=80 alphabetic words; English function-word fraction >=0.045 in first 6000 chars",
        "counts": dict(counts),
        "selected": len(ordered),
        "output": str(output),
        "jobs_output": str(jobs_output),
        "jobs_output_sha256": jobs_sha256,
        "limits": [
            "Only duplicate IDs and canonical URLs were removed; matching descriptions under different requisition URLs were kept.",
            "Same-role rows were flagged, not declared duplicates, because location detail is often missing.",
            "The selected Parquet snapshot contains descriptions and company names, but no embeddings.",
            "The English-text screen is a heuristic, not a certified language label.",
            "URL reachability has not yet been checked for the selected rows.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--latest", action="store_true", help="Resolve the current dataset commit, then pin all reads to it")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    arguments = parser.parse_args()
    if arguments.latest and arguments.revision != REVISION:
        parser.error("Use either --latest or --revision")
    revision = HfApi().dataset_info(DATASET).sha if arguments.latest else arguments.revision
    if not revision:
        raise RuntimeError("Could not resolve a pinned dataset revision")
    assert canonical_url("https://jobs.lever.co/acme/123/apply?utm_source=x") == "https://jobs.lever.co/acme/123"
    assert canonical_url("https://workforcenow.adp.com/job?jobId=1&utm_source=x") != canonical_url("https://workforcenow.adp.com/job?jobId=2")
    assert role_key({"company_id": 1, "title": "Engineer", "country": "US", "location_city": None, "location_region": None, "workplace_type": "remote"}) != role_key({"company_id": 2, "title": "Engineer", "country": "US", "location_city": None, "location_region": None, "workplace_type": "remote"})
    assert quality_issue("The team will work with you and our clients. " * 20) is None
    assert quality_issue("Wir suchen eine Person mit Erfahrung. " * 30) == "language_uncertain"
    main(arguments.target, revision, arguments.output_dir)
