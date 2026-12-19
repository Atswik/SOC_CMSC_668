# First ranking evaluation

For the midterm demo, semantic ranking is the default and hybrid ranking is future work. This frozen pilot still contains both methods because it was created earlier. Its assistant-labeled comparison is exploratory; do not present it as an independent evaluation result.

The frozen run is in `baseline_2026-10-19/`. It uses 315 Jobicy technology jobs and five synthetic candidate profiles. The candidate profiles contain no personal resumes. The job snapshot and embedding index are copied into the run folder. Their SHA-256 hashes are stored in `rankings.json` and checked before scoring.

## Initial assessment

Codex reviewed all 74 candidate/job pairs against the role descriptions. The provisional grades and short reasons are in `baseline_2026-10-19/labels_codex.csv`; the machine-readable judgments are in `assistant_judgments.json`. The computed report is `baseline_2026-10-19/results_codex.json`.

| Method | Mean Precision@10 | Mean nDCG@10 |
| --- | ---: | ---: |
| Semantic only | 0.04 | 0.7408 |
| Semantic + skill coverage | 0.04 | 0.6993 |

These are **assistant judgments**, not independent human ground truth. They are useful for finding ranking defects, but should not be presented as a validated model-quality result. The profiles are brief and omit some experience details, so the strict good-fit grade (`2`) is rare. In the security profile, hybrid ranking removed a strong SOC analyst result and promoted analytics jobs because the candidate and those jobs share Python/SQL terms. This suggests the skill signal needs a stronger role-fit check before it can help ranking.

## Label the results

If the team wants an independent check, open `baseline_2026-10-19/labels_blind.csv` in a spreadsheet. **Each row is one candidate profile paired with one job.** Read `candidate_profile` and `candidate_skills`, then read `job_title` and `job_description`. Ask: “Based on this profile, would this job be a relevant application?” Fill `relevance_0_1_2` for that row:

- `2`: Good role and skill fit based on the information given.
- `1`: Related role, but a material skill or experience mismatch remains unclear.
- `0`: Different role or clear mismatch.

For example, a Python backend profile paired with a Python backend role might receive `2`. The same profile paired with a Ruby role that only mentions Python as a bonus might receive `1`. A nursing role would receive `0`.

The same candidate profile repeats across several rows because you judge each job separately. Use `notes` for the reason when a judgment is hard. Ignore location eligibility because the synthetic profiles do not specify a location. Do not look at `candidate_details.csv` while labeling; it contains both systems' ranks and scores. Each profile/job pair appears once, even when both systems recommend it. The 74 rows can be split between teammates, but agree on the rubric first.

The CSV includes Jobicy listing URLs. The frozen description remains in the CSV if a live listing changes or expires. The synthetic profiles are in `profiles.json`.

## Calculate results

After all 74 rows have a grade, run from the project root:

```bash
./.venv/bin/python -m app.evaluation score
```

To recalculate the assistant's provisional assessment instead, run:

```bash
./.venv/bin/python -m app.evaluation score evaluation/baseline_2026-10-19/labels_codex.csv
```

This writes `results.json`. Precision@10 counts only grade `2` as relevant. nDCG@10 uses grades `0`, `1`, and `2`; its ideal ranking comes from the union of jobs returned by either method for the same profile. The report includes median search and rerank latency.

The hybrid method reranks the top 50 semantic candidates using `0.8 × semantic similarity + 0.2 × detected skill coverage`. This weight is an initial hypothesis. The skill dictionary is small, and a skill mention does not prove a job requires that skill. The evaluation is meant to test whether this version improves the Top 10, not assume that it does.

If you later add a real resume, use only a profile you approve for evaluation, keep it local, and review it for remaining personal information. Phase 1 currently removes common email addresses and U.S. phone-number patterns only.
