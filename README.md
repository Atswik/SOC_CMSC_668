# Semantic Resume-to-Job Matching Service

The complete local prototype searches a saved index of 150,000 OpenJobData listings. It embeds cleaned job descriptions and redacted candidate profiles with Qwen3 Embedding 0.6B. It searches 512 saved vector groups, then compares jobs inside the nearest 64 groups. It returns ten semantically similar listings with matched skills and experience screening for review.

## Fresh checkout

Use Python 3.12. The repository includes the code, tests, a 315-job Jobicy fallback snapshot and index, and the resume-tip rubric. The 150,000-job OpenJobData source and index are too large for a normal GitHub push and are **not included**. Without those files, the app uses the included Jobicy index. Its job listings are a frozen sample and may no longer be open.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In one terminal, start the API. `ALLOW_MODEL_DOWNLOAD=1` permits the first-run download of the BGE embedding model used by the included Jobicy index. Later runs use the local cache.

```bash
ALLOW_MODEL_DOWNLOAD=1 .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the interface:

```bash
.venv/bin/streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Upload one PDF or DOCX resume and select **Find matching jobs**. The interface accepts files up to 10 MB.

For the optional **Explain this match** and **Tips to improve** actions, install Ollama, download `qwen3:4b-instruct`, and start its local server:

```bash
ollama pull qwen3:4b-instruct
ollama serve
```

Run the tests with `.venv/bin/python -m pytest -q`.

## Restore or rebuild the full index

The full demo requires the matching `data/openjobdata_jobs_250k.parquet` snapshot and the 150,000-job vectors, IDs, centroids, groups, Faiss index, manifests, and benchmark report. These generated files are excluded from Git. To use an existing build, place its files under `data/openjobdata_qwen_index/<build-id>/` and run `python -m app.openjobdata_index activate` with its source, local manifest, and local benchmark paths. Activation verifies the source and index checksums and the benchmark result. See [the expansion guide](evaluation/EXPAND_OPENJOBDATA_INDEX.md) and [the Colab notebook](evaluation/colab_openjobdata_expand_250k.ipynb) for the build workflow. The active full index uses the local Qwen embedding model, which also needs to be downloaded separately.

## What the service does

The interface shows the extracted profile so you can check what the system used. Names and addresses may remain because redaction currently targets common emails and U.S. phone numbers only.

**Semantic similarity** is the default result order. It measures text closeness in the embedding space, not a chance of an interview or overall job fit. The interface also offers an experimental **Semantic + skill signals** order. It gives a small boost to recognized skills found in both texts. Clear experience minimums above the resume's documented duration are screened out; uncertain cases remain for review.

Use **Save job** to keep a listing in the **Saved jobs** tab. **Mark applied** moves it to the separate **Applied jobs** tab and removes it from later recommendation searches. You can undo an applied mark or remove a saved job. Both actions show a status on the result card. These states persist in `data/saved_jobs.sqlite3` across app restarts. The prototype stores them locally for one user; it has no account sync.

Each job also has two optional local-review actions:

- **Explain this match** compares the redacted resume and selected job description. It shows verified source excerpts where available and marks claims without confirmed evidence as unverified.
- **Tips to improve** uses the saved new-grad engineering rubric at `data/resume_rubric/new_grad_engineering_v1.json`. It only returns advice linked to a rubric rule and resume evidence.

These actions use the local Ollama model `qwen3:4b-instruct`. They are not needed for semantic search.

The review layer checks returned rules and evidence quotes. Unverified explanation claims need a manual source check. A missing resume mention does not prove that the applicant lacks a skill.

When the full index is restored, the demo uses its saved OpenJobData snapshot; it does not fetch live jobs for each resume. `/jobs/sync` and `/jobs/index` maintain the smaller Jobicy fallback, not the active OpenJobData index.

## Limits

The similarity score is not a hiring probability. Skill and experience signals are text matches, not verified job requirements.
