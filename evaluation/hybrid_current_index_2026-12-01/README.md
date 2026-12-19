# Blind ranking comparison on the active index

This frozen run has 62 candidate/job pairs from five synthetic profiles and the active 100,000-job index. It compares semantic ordering with skill boosts of 0.03 and 0.05. Every variant uses the same experience screen. `rankings.json` records each variant's Top 10. Do not show that file to a rater before labels are complete.

In `labels_blind.csv`, read the candidate profile and full job description for each row. Fill `relevance_0_1_2` without looking at ranking scores:

- `2`: Good role and qualification fit from the documented profile.
- `1`: Related role, but a material requirement is unclear or missing.
- `0`: Different role or a clear qualification mismatch.

Use `notes` for a short reason, especially when deciding between 0 and 1. Judge location only if the profile states a location preference; these synthetic profiles do not. A missing duration is unknown, not zero years.

For an **independent human evaluation**, a person who did not tune the ranking should fill the labels. This script cannot verify who supplied them. After every row is graded, run:

```bash
.venv/bin/python -m evaluation.current_index_hybrid score
```

The scorer checks the active-index manifest and all candidate/job IDs, then writes `results.json` with mean nDCG@10 and the share of grade-2 jobs in the Top 10. This is a small development evaluation, not a population-level quality estimate.
