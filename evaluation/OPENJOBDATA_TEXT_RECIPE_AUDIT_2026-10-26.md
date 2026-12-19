# Job-text audit — October 26, 2026

## What we checked

We compared the full OpenJobData description with the text sent to BGE. The fixed set contains 15 jobs chosen across three length bands and different heading patterns, plus four retrieved or unusually large jobs. These 19 cases are a **targeted diagnostic**, not a representative quality estimate. Each row below names one material fact from the full posting. We checked whether that fact survived in the 512-token text. The full descriptions are in `openjobdata_text_recipe_1000.json`.

| Sample row | Job | Fact checked | First recipe | Revised recipe |
| ---: | --- | --- | :---: | :---: |
| 217 | Clinical Product Specialist | Practical neurology experience | Missed | Kept |
| 476 | Area Director Dallas | 5+ years managing multiple locations | Kept | Kept |
| 938 | Seasonal Sales Associate | Weekend availability | Kept | Kept |
| 832 | Retail Promotions Manager | Lead a field-promotion team | Missed | Kept |
| 103 | Area Sales Manager | 5+ years in sales | Kept | Kept |
| 560 | Civil Engineer (Geotechnical) | 2–5 years of relevant experience | Missed | Kept |
| 537 | Stay & Play Manager | Three years of hospitality or golf experience | Missed | Kept |
| 952 | Chief Operating Officer | At least seven years of leadership | Kept | Kept |
| 723 | Urology Physician | Board certification or eligibility | Kept | Kept |
| 339 | Surety Intern | 3.2 GPA criterion | Kept | Kept |
| 616 | ML/GenAI Engineer | 3–5 years of ML or AI experience | Missed | Kept |
| 326 | Accounting Clerk | Grower-contract duties | Kept | Kept |
| 599 | Warehouse Manager | Seven years of warehouse experience | Kept | Kept |
| 783 | Senior Linux Specialist | Five years of Linux infrastructure experience | Kept | Kept |
| 39 | Staff Product Manager | Extensive product-management experience | Missed | Kept |
| 484 | Software Engineer | Three years of full-stack experience | Kept | Kept |
| 866 | Backend Python Engineer | Production Python experience | Kept | Kept |
| 75 | Security Researcher | Three years of security-research experience | Kept | Kept |
| 565 | Threat Researcher | Three years of relevant experience | Kept | Kept |

The first recipe kept **13/19** selected facts. The revised recipe kept **19/19**. We chose one fact per job after inspecting the full posting, so these counts are a regression check, **not** a measured recall rate for all job requirements. A 512-token text can still omit other important facts.

## Changes made

The revised recipe in `openjobdata_text_recipe_v2.py` selects text near role, duties, and qualification headings. It recognizes more heading forms, including `Education/Experience`, `What You Will Bring`, and `To be successful`. It treats lower-case mentions of “requirements” inside ordinary prose as prose. It removes embedded image data before tokenization. The selected 100,000-job file has three descriptions containing `data:image` text; one sampled posting contained a very large image payload. The source description remains intact for display and review.

On the same 1,000-job sample, all revised texts fit within BGE's 512-token limit. Embedding them took **24.1 seconds** after model load. The revised Top 10 overlaps the first compact recipe by 6–9 jobs across the five synthetic profiles. The security profile still returns only two clearly security-oriented roles. This audit supports using the revised text to build an index, but it does not establish recommendation quality or applicant eligibility.

The prior `OPENJOBDATA_MODEL_CHECK_2026-10-24.md` remains the frozen comparison of the original two recipes. Its compact-recipe result refers to **version 1**, not this revision.

## Reproduce

Run `./.venv/bin/python openjobdata_text_recipe_v2.py` after moving its existing result file `openjobdata_text_recipe_v2_1000.json`. Run `./.venv/bin/python -m pytest -q` for the recipe regression check and the existing service tests. The service still searches the 315-job Jobicy index. The 100,000-job OpenJobData index has not been built.
