# Full-description embedding pilot — October 26, 2026

## Decision question

Can we embed every textual description in the selected 100,000-job OpenJobData snapshot without shortening duties or qualifications, and can a different model run in Colab at useful speed?

The selected source is `data/openjobdata_jobs_100k.parquet` (SHA-256 `1d420a11795b0ed1132edd77f7cfde24bf0cbc02de0debb31cff29ac6a056771`). This is a frozen selection, not a live feed. The input tested is `Job title: <title>\nDescription: <full description>`. The only removal is `data:image/...;base64,...` payloads embedded in three descriptions. Six image payloads were removed. No textual duties or requirements were summarized or selected away.

## Exact token audit of all 100,000 selected jobs

| Model tokenizer | Published model limit | Longest input | Inputs over 8,192 |
| --- | ---: | ---: | ---: |
| `Alibaba-NLP/gte-modernbert-base` | 8,192 | 9,580 | 2 |
| `Qwen/Qwen3-Embedding-0.6B` | 32,768 | 7,942 | 0 |

Qwen's token distribution was median 655, 90th percentile 1,273, and 99th percentile 1,979. Eight inputs exceeded 4,096 tokens; none exceeded 8,192. **Qwen at a configured 8,192-token input limit covers all 100,000 jobs in this snapshot**, leaving 250 tokens above the longest measured input. The tokenizer-specific results are in `openjobdata_full_length_audit.json` and `openjobdata_full_length_audit_qwen.json`. Recheck every future snapshot: this is not a guarantee for new postings.

The raw maximum description was about 232,000 characters because it included a 229,600-character embedded image payload. Removing that payload is necessary to represent the job's text rather than its encoded image bytes. The longest *textual* description was 38,589 characters. Token counts include the title and special tokens.

## Actual Colab GPU runs

I used a Tesla T4 in the user's signed-in Google Colab notebook, `SOC Qwen3 full-description pilot.ipynb`. The notebook is saved in the user's Drive and exported to `colab_qwen_jobicy_pilot.ipynb` here. The [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) specifies a 32K context and 1,024-dimensional embeddings. The [GTE model card](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) specifies an 8,192-token context.

| Test | Result |
| --- | --- |
| Frozen Jobicy 315 jobs; same five synthetic candidate profiles | All 315 embedded, zero truncated; longest 3,591 Qwen tokens; 111.6 seconds after model load; 1,024-dimensional vectors. |
| Ten longest selected OpenJobData postings | All ten embedded at an 8,192-token setting. The 7,942-token maximum took 10.39 seconds and 10.98 GB peak allocated GPU memory. |
| Every 100th job from the selected 100,000 | 1,000 jobs embedded in 187.4 seconds, 5.34 jobs/s, with batch size one and no truncation. |

The Jobicy Top 10 lists are in `qwen_jobicy_315_colab_report.json`. The 1,000-job timing is in `qwen_openjobdata_1000_colab_benchmark.json`. Source archives used by the notebook are `colab_jobicy_inputs.zip`, `colab_openjobdata_longest_10.zip`, and `colab_openjobdata_sample_1000.zip`.

At the measured 1,000-job rate, 100,000 jobs would take about **5.2 hours of T4 embedding time** with this simple batch-one loop. This is an extrapolation, not a full-index run or a completion promise. It excludes model download, file transfers, checkpointing, retries, and index packaging. Colab disconnected shortly after the 1,000-job test completed, so a full build needs resumable batches and saved checkpoints. Colab [does not guarantee GPU availability or runtime length](https://research.google.com/colaboratory/faq.html#resource-limits).

## Provisional recommendation-quality check

The same 315 Jobicy jobs and five synthetic profiles were ranked by the application's current BGE index and by full-description Qwen vectors. I used the existing assistant judgments for BGE's results and graded the 25 newly surfaced profile/job pairs with the same 0/1/2 rubric. Each shared pair received one grade. The grades and reasons are in `qwen_vs_bge_labels_codex.csv`; calculations are in `qwen_vs_bge_eval_codex.json`.

| Assistant-labeled measure, mean across five Top 10 lists | BGE | Qwen |
| --- | ---: | ---: |
| Precision@10, grade 2 only | 0.04 | 0.06 |
| Related-or-better@10, grade 1 or 2 | 0.72 | 0.74 |
| nDCG@10 against the union of the two methods' results | 0.717 | 0.719 |

These small differences **do not establish a quality win**. They are assistant judgments, not independent human labels. The synthetic profiles are short, location and work authorization were not judged, and many jobs ask for more experience than the profiles show. Qwen's backend list was worse under this rubric; data and DevOps improved. The model change also changes query prompting, so this is a system comparison rather than a context-length-only experiment.

## Current recommendation

Do not treat BGE as the required model for the 100,000-job build. It is simply the model used by the current 315-job application. **Qwen3 Embedding 0.6B at 8,192 tokens is the choice for the next full-text prototype** because every selected job fits under its tokenizer and the longest cases ran on a T4. A later [held-out fit-label comparison](model_quality_2026-10-26/README.md) favored Qwen over the current BGE pipeline across 30 resumes (mean nDCG@10 0.8104 versus 0.7231). Those labels were AI-generated, so real-corpus human review remains necessary before claiming recommendation quality. Verify how the service will embed each new resume and measure query latency before switching it. The 100,000-job vector index has not been built.
