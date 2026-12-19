# OpenJobData Qwen IVF build

This is the 100,000-job build path. It does not change the live service until
the final `activate` command passes its check.

## Files and design

- Source: `data/openjobdata_jobs_100k.parquet`
- Model: `Qwen/Qwen3-Embedding-0.6B`
- Text: job title plus the full cleaned description. The builder removes only
  inline base64 image data. It rejects an input over 8,192 tokens.
- Checkpoint: 1,000 stable posting IDs and their normalized 1,024-number
  vectors. Each checkpoint records hashes and the source, model, and recipe.
- Retrieval: Faiss IVF with normalized inner product. This is cosine
  similarity. Faiss first selects centroid groups, then scores jobs inside the
  selected groups.

## First 10,000-job proof

Run the commands from the project root. Use Colab with a GPU for `embed`.
Keep the project and source Parquet file in persistent Drive storage so the
checkpoint folders survive a runtime reset.

```bash
python -m app.openjobdata_index embed --limit 10000 --batch-size 1 --allow-model-download
python -m app.openjobdata_index build --limit 10000 --nlist 256
python -m app.openjobdata_index benchmark --limit 10000 --nlist 256
```

The builder skips a checkpoint only if its IDs, vectors, hashes, source hash,
model, and text-recipe version all match. Rerun the same `embed` command after
a Colab disconnect. It resumes at the next invalid 1,000-job checkpoint.

The benchmark freezes 100 deterministic retrieval queries. It compares Faiss
against the exact full-vector Top 10. It chooses the smallest `nprobe` that
reaches at least 95% mean Recall@10. This checks approximate-search fidelity.
It does not claim human relevance quality.

Only activate after reviewing the generated benchmark JSON:

```bash
python -m app.openjobdata_index activate \
  --manifest data/openjobdata_qwen_index/<build-id>/ivf_flat_10000_256.json \
  --benchmark data/openjobdata_qwen_index/<build-id>/ivf_flat_10000_256_benchmark.json
```

The active pointer is `data/openjobdata_qwen_index/active.json`. Until it
exists, `/recommend` uses the current Jobicy/BGE index.

## Grow to 100,000

After the 10,000-job proof succeeds, resume the same build at 100,000:

```bash
python -m app.openjobdata_index embed --limit 100000 --batch-size 1 --allow-model-download
python -m app.openjobdata_index build --limit 100000 --nlist 256
python -m app.openjobdata_index benchmark --limit 100000 --nlist 256
```

Run `activate` only if the 100-query benchmark passes. The service loads the
active Faiss index once at startup. Each request embeds the redacted profile,
searches only its nearby IVF groups, and retrieves details for the final jobs
from Parquet.

After activation, measure the two local request stages separately on the Mac:

```bash
python -m app.openjobdata_index latency --profile evaluation/profiles.json
```

This reports Qwen resume-embedding time and Faiss IVF search time as separate
measurements. It does not include the one-time service startup load.

## Million-job growth

For a larger or newer source, keep the same metadata and vector checkpoint
format. Reuse vectors only when the posting ID and the cleaned embedding text
are unchanged. Pass the prior build folder with `--reuse-from`; the builder
checks the saved text hashes and embeds only new or changed jobs. Then build a new index from all
current vectors, start with 1,024 centroid groups, rerun the 100-query recall
benchmark, and activate only after it passes. A new source is needed before
the corpus can exceed the current quality-screened source count.
