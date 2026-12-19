# Expand the OpenJobData index

## Current status

The active Mac demo uses 150,000 jobs from a 250,000-row OpenJobData snapshot selected on December 2, 2026. Its Qwen vectors and 512-centroid index are stored locally. The 1,000-job checkpoints are in Google Drive, not the local project folder.

The selected snapshot is pinned to dataset revision `face255769cd8448355bef6da6aba9f0e0297d1a`. The selection report found 697,115 rows after its quality screen and saved 250,000 rows. The Colab notebook can select a new snapshot, save its revision and checksum, and measure the eligible count before embedding.

## Run in Colab

1. Upload `evaluation/openjobdata_expand_code.zip` to `My Drive/SOC-proj-openjobdata-index`.
2. Keep the existing `project/data/openjobdata_qwen_index/1d420a11795b-Qwen3-Embedding-0.6B-openjobdata-full-clean-v1/checkpoints` folder in Drive. The notebook checks for it.
3. Open `evaluation/colab_openjobdata_expand_250k.ipynb` in Colab with a GPU runtime. Run its cells in order. It saves the pinned revision, new Parquet source, and every 1,000-job vector checkpoint in Drive.
4. If Colab disconnects, reconnect and rerun from the first cell. The source selection is skipped only when its report, row count, and SHA-256 agree. The embedding step skips valid checkpoints.
5. Read the final benchmark result. It must have at least 100 queries and at least 0.95 mean Recall@10 before local activation.

The new selector chooses 250,000 deduplicated, quality-screened jobs. It samples by stable posting-ID hash. Existing vectors are reused only when the posting ID and complete cleaned embedding text match. The builder checks five reused vectors against the currently loaded model before proceeding. New or changed jobs get Qwen embeddings. The new index uses 512 centroid groups; the benchmark selects the smallest tested `nprobe` that reaches the recall target.

The selection stops if the pinned snapshot has fewer than 250,000 usable jobs. The builder stops if a job exceeds Qwen's 8,192-token input cap. Neither case changes the active demo.

## Move the result to the Mac

For a partial build, such as 150,000 jobs, keep the verified 250,000-row source Parquet file. Use the partial count in every index asset and manifest filename below. The deployment helper accepts a source with more rows than the index because the source checksum still identifies the exact snapshot.

Download the new `openjobdata_jobs_250k.parquet` from Drive to the project `data` folder. Download these files from the **new** Drive build folder into one matching folder under `data/openjobdata_qwen_index/`:

- `ivf_flat_250000_512.json`
- `ivf_flat_250000_512_benchmark.json`
- `ivf_flat_250000_512.faiss`
- `ids_250000.npy`
- `vectors_250000.npy`
- `centroids_250000_512.npy`
- `groups_250000_512.npy`

The notebook prints the exact build folder. Then run this from the project root, replacing `<new-build-id>` with that folder name:

```bash
.venv/bin/python -m evaluation.prepare_openjobdata_deploy \
  --source data/openjobdata_jobs_250k.parquet \
  --manifest data/openjobdata_qwen_index/<new-build-id>/ivf_flat_250000_512.json \
  --benchmark data/openjobdata_qwen_index/<new-build-id>/ivf_flat_250000_512_benchmark.json \
  --assets data/openjobdata_qwen_index/<new-build-id>
```

That command verifies the source and downloaded array checksums. It writes `*_local.json` copies with Mac paths. It does **not** switch the active index. To switch after validation:

```bash
.venv/bin/python -m app.openjobdata_index activate \
  --source data/openjobdata_jobs_250k.parquet \
  --manifest data/openjobdata_qwen_index/<new-build-id>/ivf_flat_250000_512_local.json \
  --benchmark data/openjobdata_qwen_index/<new-build-id>/ivf_flat_250000_512_benchmark_local.json
```

Restart the API after activation. Check that `data/openjobdata_qwen_index/active.json` reports `"count": 250000`, then run one resume through the Streamlit demo. Keep the previous index and source until this check passes.

## Limits

- This expands index capacity. It does not prove that every application link is still open or that every result meets the candidate's requirements.
- The benchmark measures approximate-search fidelity against exact vector search. It does not measure human job relevance.
- Old checkpoint metadata did not record a Hugging Face model commit. The five-vector compatibility check reduces the risk of mixing model versions, but a future build should record and pin that commit explicitly.
