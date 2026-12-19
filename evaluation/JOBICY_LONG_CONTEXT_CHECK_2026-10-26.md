# Jobicy 315-job context-length check — October 26, 2026

## Original index audit

The application's original 315-job index uses `BAAI/bge-small-en-v1.5` and the full text from `app.job_index.job_text`. All 315 jobs have vectors, but **296 of the 315 input texts exceeded BGE's 512-token input limit**. Their text was truncated during embedding. This is a text-input limit, not a failure to store job vectors. The frozen job snapshot has SHA-256 `25fc7819eb924e51f3ba0580677e2df22b81e6f641d1f41e4c3c8c3d68711114` and matches the original index's snapshot.

The count uses BGE's tokenizer on each original `job_text` and compares the resulting length with `model.max_seq_length == 512`. It does not count tokens in the source description alone. A job can still produce a vector when its input exceeds the limit; that vector represents only the retained beginning of the input.

## Matched 512-versus-1,024 test

I embedded the same 315 frozen jobs and the same five synthetic candidate profiles with `Alibaba-NLP/gte-modernbert-base`. Both runs used its full-description input, normalized vectors, and cosine similarity. Only `max_seq_length` changed. The output files are `gte_512_315/report.json`, `gte_1024_315/report.json`, and their matching `vectors.npy` files. The runner is `compare_long_context_315.py`. This test does not replace the application's BGE index.

| Measure | GTE at 512 | GTE at 1,024 |
| --- | ---: | ---: |
| Jobs embedded | 315 | 315 |
| Job inputs above configured limit, using GTE tokenizer | 296 | 203 |
| Candidate inputs above configured limit | 0 | 0 |
| Job embedding time after warm-up on this Mac, CPU only | 376 s | 1,132 s |
| Vector dimensions | 768 | 768 |

At 1,024 tokens, 93 additional job inputs fit entirely. The remaining 203 still lose text, although more of it is retained than at 512. The two GTE runs use identical model weights. BGE's token counts and GTE's token counts come from their respective tokenizers; do not treat their token positions as identical.

## Recommendation changes

Top-10 job overlap between GTE at 512 and 1,024 tokens was:

| Synthetic candidate | Shared jobs out of 10 |
| --- | ---: |
| Backend | 8 |
| Frontend | 6 |
| Data | 7 |
| DevOps | 8 |
| Security | 8 |

I reviewed the changed titles and descriptions against the profiles. The effect was mixed:

- **Useful change:** For the security profile, the 1,024-token list adds a Security Operations Analyst and removes a go-to-market engineering analyst.
- **Useful change:** For the DevOps profile, it adds an infrastructure engineer and removes a telecom voice-deployment engineer.
- **Questionable change:** For the frontend profile, it removes a Frontend-Focused Full Stack Developer and adds a Technical Lead role that asks for seven or more years of experience; the synthetic candidate has three years.
- **Questionable change:** For the data profile, it removes a Data Analyst and adds senior analytics/statistics roles. Those roles may be related, but the extra seniority is a poor fit for the short candidate profile.

Compared with the application's original BGE Top 10, the 1,024-token GTE list shares only 1–6 jobs per profile. That comparison changes both the model and the context length, so it cannot isolate the value of more context. In a qualitative review, GTE's data results look more focused on data roles, while BGE's frontend results include more directly titled frontend jobs. Neither is consistently better across all five profiles.

## Decision and limits

**No demonstrated recommendation-quality gain justifies switching the application to GTE at 1,024 tokens yet.** The longer run took about three times as long as GTE at 512 on this Mac, and the observed Top 10 changes helped some profiles and hurt others. This is a provisional review, not an independent relevance evaluation. The synthetic profiles do not specify location or work authorization, and many listings have seniority requirements that the current semantic ranker does not enforce.

The original BGE index has a substantial truncation problem. A compact job-text recipe that keeps the actual duties and requirements within BGE's limit remains the more practical next candidate. Evaluate that recipe with labeled matches before rebuilding a larger index. The planned 100,000-job OpenJobData index has not been built.

To repeat the two GTE runs, move or delete their output directories first, then run from the project root:

```bash
./.venv/bin/python -m evaluation.compare_long_context_315 --max-tokens 512
./.venv/bin/python -m evaluation.compare_long_context_315 --max-tokens 1024
```
