# Hybrid ranking check — December 1, 2026

## Decision

Keep semantic similarity as the default ranking. Keep the current 0.03 skill boost experimental. Do not add an experience percentage to the score: documented experience is used to exclude only clear shortfalls. The old 55% semantic / 30% skills / 15% experience proposal is not supported by this test.

## Fixed-label weight experiment

The frozen [model-quality set](model_quality_2026-10-26/README.md) contains 30 resumes, 71 jobs, and 944 labeled pairs. A separate Qwen2.5-32B model generated the fit labels; they are not human judgments. Qwen3 embedding vectors were saved before this experiment. We compared `cosine similarity + weight × skill coverage`, where skill coverage is the share of detected job skills also detected in the resume. This isolates the skill weight; it does not apply the production experience screen.

We used five resumes from each of software, data, and finance to choose a weight. The remaining five from each domain were held out. The best development weight was 0.05, but it did not improve mean held-out nDCG@10:

| Weight | Held-out mean nDCG@10 | Good-fit jobs in Top 10 |
| --- | ---: | ---: |
| 0, semantic only | 0.8353 | 0.4667 |
| 0.03, current experiment | 0.8355 | 0.4733 |
| 0.05, selected on development set | 0.8349 | 0.4867 |

The selected weight changed mean nDCG@10 by -0.0004 versus semantic only. Its paired bootstrap interval was -0.0149 to 0.0147. Four held-out resumes improved, five worsened, and six were unchanged. The small good-fit increase alone does not establish a better overall order. See [the machine-readable report](skill_weight_experiment_2026-12-01.json).

## Current OpenJobData index

[The first blind set](hybrid_current_index_2026-12-01/README.md) contains 62 unique candidate/job pairs across five synthetic profiles. User-provided grades arrived on December 2: 7 zeros, 53 ones, and 2 twos. On this frozen run, mean nDCG@10 was 0.8772 for semantic only, 0.9174 for the current 0.03 boost, and 0.9123 for 0.05. The 0.03 boost moved one grade-2 backend job into its Top 10. Three profiles had only grade-1 jobs in the judged pool, so they could not distinguish the ranking options. The run does not establish a general quality gain.

The grading also revealed that the synthetic backend and frontend profiles stated “three years of ... development,” which the experience parser had returned as unknown. Their clearly overqualified jobs were therefore not screened out. The parser now recognizes that general phrasing and passes the full test suite. [The refreshed run](hybrid_current_index_2026-12-02/results.json) carries over 53 unchanged candidate/job grades and includes seven new user-provided grades. The 60 grades are 58 ones and 2 twos; no pair received zero.

| Corrected pipeline | Mean nDCG@10 | Good-fit jobs across five Top 10 lists |
| --- | ---: | ---: |
| Semantic only | 0.9592 | 2 |
| 0.03 skill boost | 0.9652 | 2 |
| 0.05 skill boost | 0.9774 | 2 |

All the ordering difference comes from the backend profile: its one grade-2 job moves from rank 7 to rank 4 with 0.03, then to rank 2 with 0.05. The frontend grade-2 job stays at rank 1 for every method. The other three profiles have only grade-1 pairs and cannot distinguish rankings. This does not establish that 0.05 generalizes; the separate external-label holdout did not show an nDCG gain for 0.05. Keep semantic as the default and the current 0.03 boost experimental.

These small samples do not validate broad applicant fit or hiring outcomes. They support keeping the default simple while testing the experimental order with labels from the actual index.
