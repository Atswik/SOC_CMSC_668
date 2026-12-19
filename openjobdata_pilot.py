"""Small, repeatable quality check for OpenJobData's current active view."""

import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import requests


DATASET = "scholarweave/Jobs-Dataset-v2"
MANIFEST_URL = (
    f"https://huggingface.co/datasets/{DATASET}/resolve/main/"
    "data/manifests/current.json"
)
ROWS_URL = "https://datasets-server.huggingface.co/rows"
MIN_DESCRIPTION_CHARS = 300
SAMPLE_SIZE = 1_000
LINK_CHECK_SIZE = 30
LINK_CHECK_HOST_SUFFIXES = (
    "adp.com", "ashbyhq.com", "dayforcehcm.com", "greenhouse.io",
    "icims.com", "lever.co", "myworkdayjobs.com", "oraclecloud.com",
    "paycomonline.net", "paylocity.com", "smartrecruiters.com",
)


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def usable_url(value):
    if not nonempty(value):
        return False
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def checked_link_host(value):
    host = urlparse(value).hostname or ""
    return any(host == suffix or host.endswith("." + suffix) for suffix in LINK_CHECK_HOST_SUFFIXES)


def main():
    session = requests.Session()
    session.headers["User-Agent"] = "SOC-course-project-data-pilot/1.0"
    manifest_response = session.get(MANIFEST_URL, timeout=30)
    manifest_response.raise_for_status()
    manifest = manifest_response.json()
    total = manifest["totals"]["active_jobs"]

    # Ten evenly spaced windows avoid sampling only one ATS, which may be sorted by ID.
    rng = random.Random(668)
    window = SAMPLE_SIZE // 10
    rows = []
    for part in range(10):
        lower = part * total // 10
        upper = (part + 1) * total // 10 - window
        offset = rng.randint(lower, upper)
        response = session.get(
            ROWS_URL,
            params={
                "dataset": DATASET,
                "config": "minimal-active-current",
                "split": "active",
                "offset": offset,
                "length": window,
            },
            timeout=45,
        )
        response.raise_for_status()
        page = response.json()
        if page["num_rows_total"] != total or len(page["rows"]) != window:
            raise RuntimeError("Dataset changed during sampling; rerun the pilot")
        rows.extend(item["row"] for item in page["rows"])

    as_of = datetime.fromisoformat(manifest["active"]["as_of"])
    fresh_cutoff = as_of - timedelta(days=7)
    measures = Counter()
    ids = []
    hosts = Counter()
    eligible = []
    for row in rows:
        description = row.get("description_plain") or ""
        has_description = len(description.strip()) >= MIN_DESCRIPTION_CHARS
        has_id = nonempty(row.get("posting_id"))
        has_url = usable_url(row.get("apply_url"))
        last_seen = row.get("last_seen_at")
        seen_at = datetime.fromisoformat(last_seen.replace("Z", "+00:00")) if last_seen else None
        fresh = bool(seen_at and seen_at.replace(tzinfo=seen_at.tzinfo or timezone.utc) >= fresh_cutoff)
        measures.update(
            description_300_plus=has_description,
            posting_id=has_id,
            valid_url=has_url,
            seen_in_last_7_days=fresh,
            all_basic_checks=has_description and has_id and has_url and fresh,
        )
        if has_id:
            ids.append(row["posting_id"])
        if has_url:
            hosts[urlparse(row["apply_url"]).netloc.lower()] += 1
        if has_description and has_id and has_url and fresh:
            eligible.append(row)

    eligible = [row for row in eligible if checked_link_host(row["apply_url"])]
    rng.shuffle(eligible)
    link_results = Counter()
    link_examples = []
    for row in eligible[:LINK_CHECK_SIZE]:
        url = row["apply_url"]
        try:
            response = session.get(url, timeout=12, allow_redirects=False, stream=True)
            status = response.status_code
            final_url = response.url
            response.close()
            result = "reachable_or_redirect" if status < 400 else "blocked_or_closed"
        except requests.RequestException:
            status = None
            final_url = None
            result = "network_error"
        link_results[result] += 1
        link_examples.append({"posting_id": row["posting_id"], "url": url, "status": status, "result": result, "final_url": final_url})

    report = {
        "dataset": DATASET,
        "manifest_updated_at": manifest["updated_at"],
        "active_as_of": manifest["active"]["as_of"],
        "active_jobs_claimed": total,
        "sample_size": len(rows),
        "sampling": "10 seeded, evenly spaced windows of 100 rows in dataset-viewer order",
        "description_threshold_chars": MIN_DESCRIPTION_CHARS,
        "counts": dict(measures),
        "unique_posting_ids": len(set(ids)),
        "top_url_hosts": hosts.most_common(10),
        "link_checks": dict(link_results),
        "link_examples": link_examples,
        "notes": "Link checks use known ATS hosts without following redirects. HTTP reachability does not prove a job is open.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    assert usable_url("https://example.org/job")
    assert not usable_url("javascript:alert(1)")
    assert not nonempty("  ")
    assert checked_link_host("https://jobs.ashbyhq.com/example")
    assert not checked_link_host("https://jobs.ashbyhq.com.evil.test/example")
    main()
