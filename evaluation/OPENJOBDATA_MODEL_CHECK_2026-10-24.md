# Embedding model and text-length check — October 24, 2026

## Question

Should we keep `BAAI/bge-small-en-v1.5` for the planned 100,000-job index despite its 512-token input limit?

## Controlled comparison

The main test used 1,000 evenly spaced jobs from the selected OpenJobData snapshot and the five synthetic profiles in `evaluation/profiles.json`. It used the same BGE model, profile text, and cosine ranking for both methods. Only the job text changed:

- **Current:** title and full description; the model silently cuts text after 512 tokens.
- **Compact:** title and selected duties/requirements excerpts; every encoded input fits within 512 tokens. If headings are absent, it uses the beginning and end.

The source Parquet SHA-256 is `1d420a11795b0ed1132edd77f7cfde24bf0cbc02de0debb31cff29ac6a056771`. The profiles SHA-256 is `a9300b7ced44a4511f70bc11b91126d76a11863c64c0cc54d69c5ef7810957cb`. Run `./.venv/bin/python openjobdata_text_recipe_test.py` to repeat the experiment after removing or renaming its existing output file.

| Measure | Current | Compact |
| --- | ---: | ---: |
| Inputs over 512 tokens | 656 / 1,000 | 0 / 1,000 |
| Job-embedding time after model load | 25.90 s | 24.81 s |
| Direct role-family matches in five Top 10 lists | 10 / 50 | 11 / 50 |
| Direct or adjacent role-family matches | 32 / 50 | 32 / 50 |

Top 10 overlap by profile was backend 8, frontend 5, data 7, DevOps 7, and security 5. The role-family grades are in `openjobdata_text_recipe_role_screen.json`. I assigned each grade once to the union of both methods' results. The screen used job titles, plus description excerpts for ambiguous roles. It is an **assistant judgment**, not independent human ground truth or a test of full application eligibility. Five short synthetic profiles and 1,000 sampled jobs cannot establish performance on the full corpus. The security profile had only two plausible roles in either Top 10; removing truncation did not solve that ranking problem.

## Longer-context candidate

I tested [`Alibaba-NLP/gte-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-modernbert-base) as a local alternative. Its model card lists an 8,192-token maximum and 768-dimensional output. For a bounded speed check I set its limit to **1,024 tokens** and used 40 evenly spaced jobs from the same sample. This is a timing check, not a quality comparison: 40 broad jobs are too few for five role-specific queries.

| Model and recipe | 40-job embedding time | Inputs over configured limit | Dimensions |
| --- | ---: | ---: | ---: |
| BGE current | 1.07 s | 27 | 384 |
| BGE compact | 1.02 s | 0 | 384 |
| GTE full description, 1,024-token cap | 100.19 s | 10 | 768 |

This timing includes embedding the 40 jobs after model warm-up; it excludes model download and loading. A 200-job GTE run at 1,024 tokens and a 300-job run at 2,048 tokens were stopped because they remained slow after several minutes. We have no credible ranking-quality result for GTE. Its larger context alone does not justify changing the model, and the speed result on this Mac makes a full local build less practical. The model weights remain in `.model-cache`; the application still uses BGE.

## Decision

**Keep BGE for the next index build.** The compact text recipe is the leading option because it prevents silent truncation without a measured speed penalty or a clear loss in this provisional role-family screen. Treat the recipe as experimental until we review full job descriptions for a small labeled set. Do not claim that either method reliably identifies jobs a candidate can apply for: seniority, location, and requirements need separate checks. The 100,000-job embedding index has not been built.

**October 26 update:** The full-description review found material omissions in this first compact recipe. The revised recipe and its targeted audit are in `OPENJOBDATA_TEXT_RECIPE_AUDIT_2026-10-26.md`. The measurements above remain the frozen October 24 experiment.

Run `./.venv/bin/python openjobdata_long_model_test.py` to repeat the 40-job speed check after removing or renaming its output file. Existing project tests: `./.venv/bin/python -m pytest -q` → 9 passed.
