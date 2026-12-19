# Follow-up labels after experience-parser fix

The experience screen now reads explicit phrases such as “three years of Python backend development.” A new candidate pool was frozen from the same active 100,000-job index and five synthetic profiles.

The 60-pair `labels_blind.csv` carries over 53 grades from the December 1 run where the candidate profile and job details match exactly. Only the seven rows in `new_pairs_blind.csv` need fresh grades. For each, read the candidate profile and job description, then fill `relevance_0_1_2`:

- `2`: Good role and qualification fit from the documented profile.
- `1`: Related role, but a material requirement is unclear or missing.
- `0`: Different role or a clear qualification mismatch.

Give a short reason in `notes`. Do not inspect `rankings.json` before grading. Once the seven grades are merged into the corresponding rows of `labels_blind.csv`, run:

```bash
SOC_EVAL_RUN=hybrid_current_index_2026-12-02 .venv/bin/python -m evaluation.current_index_hybrid score
```

The scorer checks the frozen index and candidate/job IDs before comparing semantic, 0.03, and 0.05 ranking.
