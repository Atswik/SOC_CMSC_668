# OpenJobData data-quality pilot — October 22, 2026

Source: [OpenJobData Jobs Dataset](https://huggingface.co/datasets/scholarweave/Jobs-Dataset-v2). Run with `./.venv/bin/python openjobdata_pilot.py`.

The source manifest reported **1,736,670 active jobs** at `2026-10-22T14:38:32Z`. This is the publisher's active-row count, not our validated count. The pilot sampled 100 rows from each of ten seeded, evenly spaced windows in Hugging Face's `minimal-active-current` view. It did not download the historical archive or create embeddings.

| Check | Sample result |
| --- | ---: |
| Rows inspected | 1,000 |
| Distinct, nonempty posting IDs | 1,000 |
| Valid HTTP(S) application URL | 1,000 |
| Description at least 300 characters | 763 |
| Last observed within seven days of the manifest time | 889 |
| Passed all four basic checks | **689** |
| Application URLs checked by HTTP GET | 30 |
| URLs returning HTTP 2xx/3xx | 30 |

The **68.9%** pass rate describes this sample. The sample covers different parts of the dataset, but each 100-row window contains nearby records. It is not a full-corpus audit or a precise population estimate. A description-length check does not establish text quality or language. Link checks were limited to known hiring-system hosts and did not follow redirects. A reachable application URL does not establish that the role remains open or that the page accepts applications.

**Decision:** OpenJobData is promising enough for a larger ingestion test. Before calling 100,000 jobs usable, read a pinned current manifest, filter and deduplicate the actual snapshot, count rows with meaningful descriptions and links, and inspect a few returned job pages by hand. Do not treat `posted_at` as a freshness guarantee; the publisher warns it can be inaccurate. Record `last_seen_at`, the manifest timestamp, and source attribution. Build vectors only after those checks.

The 100,000-job search index is **not built**. The current service still searches the 315-job Jobicy prototype.

## Full pinned active-snapshot audit

Run with `./.venv/bin/python openjobdata_full_audit.py`. The script scans only the five needed columns in all 64 *current active* Parquet shards. It pins Hugging Face revision `474bfd8df4345481de3bc7a091c799324c2d0e9f` and manifest SHA-256 `ffba1d6890218f9ff6ee793ac2e645c39518a06769fd8cc9c24c4713b2cac446`. The manifest timestamp is `2026-10-22T14:38:32Z`. The active files total 1,206,272,204 compressed bytes. The 1,736,670 scanned rows matched the manifest exactly.

| Check | Full active snapshot |
| --- | ---: |
| Rows with a nonempty posting ID | 1,736,670 |
| Rows with a nonempty title | 1,735,037 |
| Rows with a syntactically valid HTTP(S) application URL | 1,736,428 |
| Rows with at least 300 stripped description characters | 911,197 |
| Rows last observed within seven days of the manifest time | 1,505,747 |
| Rows passing **all five** checks | **829,904** |
| Distinct posting IDs among passing rows | **829,904** |

The exact mechanical pass rate is **47.8%**, lower than the 68.9% pilot result. The pilot's clustered windows were useful for discovery but not representative enough to estimate the full-dataset rate. The count shows that the source has more than enough candidates for a 100,000-job index. It does **not** prove that all 829,904 roles are open, written in English, non-duplicated by application URL, or suitable for our intended users. This audit did not create embeddings.

## Conservative duplicate check and candidate selection — October 23

Run `./.venv/bin/python openjobdata_select.py` to repeat the selection from the same pinned revision. It first applies the five eligibility checks above. It then removes repeated posting IDs and repeated canonical application URLs. URL normalization removes known tracking parameters but preserves job-identifying parameters such as ADP's `jobId`.

| Stage | Count |
| --- | ---: |
| Mechanically eligible rows | 829,904 |
| Repeated posting IDs removed | 0 |
| Repeated canonical application URLs removed | 6 |
| Retained after safe automatic removal | **829,898** |
| Same company/role/location and identical description, but different URL — **kept for review** | 84,297 |
| Same company/role/location and different description — **kept** | 108,108 |
| Deterministically selected candidate IDs | **100,000** |

The first draft also removed the 84,297 identical-description rows. A spot check found different requisition IDs and URLs with no city or region recorded. They can be separate openings. That draft is preserved in files marked `SUPERSEDED`; **do not use it**. The corrected selection keeps these rows and removes only clear ID/URL duplicates.

The October 23 candidate file contained metadata only. It was superseded on October 24 by a re-selection that adds company names, cleans descriptions, and screens weak retrieval text. The deduplication rule remains unchanged. Superseded outputs are retained with `SUPERSEDED` in their names; do not use them as the current snapshot.

## Hydrated and screened 100,000-job snapshot — October 24

The same pinned source yielded 812,682 deduplicated records with company names in its lookup. Cleaning and a conservative text screen left **727,802 candidates**. The screen requires at least 300 cleaned characters, at least 80 alphabetic words, and an English function-word fraction of at least 0.045 in the first 6,000 characters. It excluded 36,451 short records and flagged 48,429 as language-uncertain. This is a heuristic, not a certified language label. It can reject some English descriptions or retain bilingual ones.

The deterministic selection now includes **100,000 distinct posting IDs and canonical URLs**, all with company names and cleaned descriptions. Its metadata is in [`data/openjobdata_candidates_100k.jsonl`](data/openjobdata_candidates_100k.jsonl). Its descriptions and metadata are in [`data/openjobdata_jobs_100k.parquet`](data/openjobdata_jobs_100k.parquet). Neither file contains embeddings. The two files have matching ID sets.

The spot check in `data/openjobdata_validation.json` reviewed 1,000 selected descriptions and 30 application links across ten hiring systems. All 1,000 descriptions passed the recorded screen. Of the links, 27 returned HTTP 2xx and three redirected. We also inspected three employer pages that showed the specific job and an application action. This is sample evidence, not proof that all 100,000 roles remain open.

## First embedding benchmark

`./.venv/bin/python openjobdata_embedding_benchmark.py` embedded 1,000 selected jobs with the existing local `BAAI/bge-small-en-v1.5` model and the project's current job-text recipe. After one warm-up text, encoding took **23.85 seconds** (41.92 jobs/second) and returned 384-dimensional vectors. The model limit is 512 tokens, but **653 of 1,000 job texts exceeded it**. Median input length was 657 tokens; the 90th percentile was 1,304. The current recipe would truncate many descriptions. Do not run the full 100,000 embedding batch until we choose and evaluate a text recipe that preserves important requirements. This single-machine timing is not a full-build guarantee.
