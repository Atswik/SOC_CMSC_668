"""Spot-check language and employer application links in the 100k snapshot."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as parquet
import requests

from openjobdata_pilot import checked_link_host
from openjobdata_select import JOBS_OUTPUT, OUTPUT, quality_issue


REPORT = Path("data/openjobdata_validation.json")
SOURCES = ("paycom", "greenhouse", "icims", "dayforce", "adp", "jazzhr", "bamboohr", "lever", "ashbyhq", "personio")
EXTRA_ATS_HOSTS = ("applytojob.com", "bamboohr.com", "personio.com", "personio.de")


def safe_host(url):
    host = urlsplit(url).hostname or ""
    return checked_link_host(url) or any(host == suffix or host.endswith("." + suffix) for suffix in EXTRA_ATS_HOSTS)


def main():
    if REPORT.exists():
        raise FileExistsError("Validation report already exists")
    reader = parquet.ParquetFile(JOBS_OUTPUT)
    sample = []
    for batch in reader.iter_batches(batch_size=1000, columns=["posting_id", "title", "description"]):
        sample.extend(batch.to_pylist()[:1000 - len(sample)])
        if len(sample) == 1000:
            break
    sample_counts = Counter(quality_issue(row["description"]) or "pass" for row in sample)

    by_source = defaultdict(list)
    for line in OUTPUT.open(encoding="utf-8"):
        row = json.loads(line)
        source = row["posting_id"].split(":", 1)[0]
        if source in SOURCES and len(by_source[source]) < 3 and safe_host(row["apply_url"]):
            by_source[source].append(row)

    session = requests.Session()
    session.headers["User-Agent"] = "SOC-course-project-validation/1.0"
    links = []
    for source in SOURCES:
        for row in by_source[source]:
            try:
                response = session.get(row["apply_url"], timeout=12, allow_redirects=False, stream=True)
                status = response.status_code
                content_type = response.headers.get("Content-Type", "")
                response.close()
            except requests.RequestException:
                status = None
                content_type = ""
            links.append({
                "source": source,
                "posting_id": row["posting_id"],
                "url": row["apply_url"],
                "status": status,
                "content_type": content_type,
            })

    report = {
        "snapshot_rows": reader.metadata.num_rows,
        "language_quality_sample_size": len(sample),
        "language_quality_sample_counts": dict(sample_counts),
        "link_status_counts": dict(Counter(
            "network_error" if link["status"] is None else
            "http_2xx" if 200 <= link["status"] < 300 else
            "redirect" if 300 <= link["status"] < 400 else "http_error"
            for link in links
        )),
        "links": links,
        "limits": "A 2xx response shows reachability, not that the specific role accepts applications. Language screening is heuristic.",
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "links"}, indent=2))


if __name__ == "__main__":
    assert safe_host("https://jobs.ashbyhq.com/example")
    assert not safe_host("https://jobs.ashbyhq.com.evil.test/example")
    main()
