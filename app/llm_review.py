from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx
import numpy as np
from pydantic import ValidationError

from .job_index import JobIndexError
from .openjobdata_index import load_qwen_model
from .schemas import CandidateProfile, JobListing, MatchExplanation, ResumeTip, ResumeTips

MODEL_NAME = os.getenv("OLLAMA_REVIEW_MODEL", "qwen3:4b-instruct")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
RUBRIC_PATH = Path(__file__).resolve().parents[1] / "data" / "resume_rubric" / "new_grad_engineering_v1.json"
SEMANTIC_EVIDENCE_THRESHOLD = 0.68


class ReviewError(ValueError):
    pass


def _rubric() -> dict:
    try:
        return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReviewError("The local resume rubric could not be loaded.") from error


def _parse_model_json(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else ""
        if content.rstrip().endswith("```"):
            content = content.rstrip()[:-3]
    start = content.find("{")
    if start < 0:
        raise json.JSONDecodeError("No JSON object found", content, 0)
    value, _ = json.JSONDecoder().raw_decode(content[start:])
    if not isinstance(value, dict):
        raise json.JSONDecodeError("Expected a JSON object", content, start)
    return value


def _ollama_json(prompt: str, schema: dict) -> dict:
    last_error: Exception | None = None
    for output_limit in (900, 1200):
        try:
            response = httpx.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": MODEL_NAME,
                    "stream": False,
                    "format": schema,
                    "options": {"temperature": 0, "num_predict": output_limit},
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return valid JSON only. Never use knowledge outside the supplied texts and rubric.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                },
                timeout=120,
            )
            response.raise_for_status()
            payload = response.json()
            if payload.get("done_reason") == "length":
                last_error = ReviewError("The local review response exceeded its output limit.")
                continue
            return _parse_model_json(payload["message"]["content"])
        except (httpx.HTTPError, KeyError, TypeError, json.JSONDecodeError) as error:
            last_error = error
    raise ReviewError("The local review model returned invalid JSON after two attempts.") from last_error


def _has_quote(quote: str | None, text: str) -> bool:
    if not quote:
        return False
    normalize = lambda value: " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())
    return normalize(quote) in normalize(text)


def _resume_segments(text: str) -> list[str]:
    segments = [" ".join(line.split()) for line in text.splitlines()]
    segments = [segment for segment in segments if len(segment) >= 25]
    return segments[:80] or [" ".join(text.split())]


def _semantic_resume_evidence(evidence: str | None, resume_text: str) -> tuple[str, str] | None:
    if not evidence:
        return None
    if _has_quote(evidence, resume_text):
        return evidence, "direct_quote"
    segments = _resume_segments(resume_text)
    try:
        vectors = load_qwen_model().encode(
            [evidence, *segments], normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
    except (JobIndexError, OSError, ValueError):
        return None
    best_position = int(np.argmax(vectors[1:] @ vectors[0])) + 1
    best_score = float(vectors[best_position] @ vectors[0])
    if best_score < SEMANTIC_EVIDENCE_THRESHOLD:
        return None
    return segments[best_position - 1], "semantic_support"


def _safe_recommendation(text: str, source_text: str) -> bool:
    if re.search(r"\b(?:such as|for example|e\.g\.)\b|[\"“”]", text, re.IGNORECASE):
        return False
    source_numbers = set(re.findall(r"\d+(?:\.\d+)?", source_text))
    return set(re.findall(r"\d+(?:\.\d+)?", text)).issubset(source_numbers)


def explain_match(profile: CandidateProfile, job: JobListing) -> MatchExplanation:
    job_text = f"{job.title}\n{job.description}"
    prompt = f"""
Compare this resume and job description. Return JSON with exactly these keys:
{{
  "gaps_to_review": [{{"summary": "...", "job_evidence": "exact quote"}}],
  "matches": [{{"summary": "...", "resume_evidence": "exact quote", "job_evidence": "exact quote"}}],
  "takeaway": "..."
}}

Rules:
- Return at most two matches and two gaps to review.
- Decide gaps_to_review first. It is mandatory when a job capability is not clearly mentioned in the resume.
- Every evidence field must be an exact quote from the supplied text.
- Put an item in matches only when both a resume quote and job quote support it.
- Put an item in gaps_to_review only when the job quote is present and the resume does not clearly mention it.
- List each job technology or capability that is specifically mentioned in the job but not clearly mentioned in the resume under gaps_to_review, up to two items.
- Do not mention a missing skill or capability in takeaway unless it is also listed in gaps_to_review.
- A gap means the job mentions something the resume does not clearly mention. Never say the candidate lacks it.
- Do not calculate fit, hiring probability, years of experience, or seniority.
- Write each summary as one complete sentence and the takeaway as one or two complete sentences. Do not cut off a sentence to meet a length target.
- Keep each evidence quote under 220 characters.

RESUME:
{profile.redacted_text}

JOB TITLE: {job.title}
JOB DESCRIPTION:
{job.description}

OUTPUT SCHEMA:
{json.dumps(MatchExplanation.model_json_schema())}
"""
    try:
        result = MatchExplanation.model_validate(_ollama_json(prompt, MatchExplanation.model_json_schema()))
    except ValidationError as error:
        raise ReviewError("The local review model returned an incomplete match explanation.") from error
    verified_matches = []
    unverified_matches = []
    for point in result.matches:
        resolved_evidence = _semantic_resume_evidence(point.resume_evidence, profile.redacted_text)
        if not resolved_evidence or not _has_quote(point.job_evidence, job_text):
            unverified_matches.append(point.summary)
            continue
        point.resume_evidence, point.resume_evidence_level = resolved_evidence
        verified_matches.append(point)
    verified_gaps = []
    unverified_gaps = []
    for point in result.gaps_to_review:
        if _has_quote(point.job_evidence, job_text):
            verified_gaps.append(point)
        else:
            unverified_gaps.append(point.summary)
    result.limited = bool(unverified_matches or unverified_gaps)
    result.matches = verified_matches
    result.gaps_to_review = verified_gaps
    result.unverified_matches = unverified_matches
    result.unverified_gaps_to_review = unverified_gaps
    if result.limited:
        result.takeaway = "Review the points below against your resume and the full job description."
    return result


def improve_resume(profile: CandidateProfile, job: JobListing) -> ResumeTips:
    rubric = _rubric()
    rules_by_id = {rule["id"]: rule for rule in rubric["rules"]}
    allowed_rule_ids = set(rules_by_id)
    source_text = f"{profile.redacted_text}\n{job.description}\n{json.dumps(rubric)}"
    prompt = f"""
Review the resume using only this stored rubric and the selected job. Return JSON with exactly these keys:
{{
  "rubric_id": "{rubric['id']}",
  "tips": [{{"rule_id": "...", "status": "improve|looks_good|cannot_assess", "resume_evidence": "exact quote", "job_evidence": "exact quote", "recommendation": "..."}}]
}}

Rules:
- Return at most four tips.
- Use only these rule ids: {sorted(allowed_rule_ids)}.
- Return at most one tip for each rule id.
- For every tip, include an exact resume quote and an exact job-description quote as evidence.
- Recommend a change only when the rule and evidence support it.
- Omit a rule if it cannot produce role-specific advice from both texts. Do not return empty or null recommendations.
- Never invent accomplishments, metrics, skills, or experience.
- Do not draft a replacement bullet, example metric, hypothetical number, or sample accomplishment. State only the type of truthful evidence the user could add if it exists.
- When suggesting tailoring for the job, say "if accurate" and cite a job requirement inside the recommendation.

RUBRIC:
{json.dumps(rubric, ensure_ascii=False)}

RESUME:
{profile.redacted_text}

SELECTED JOB:
Title: {job.title}
Description: {job.description}

OUTPUT SCHEMA:
{json.dumps(ResumeTips.model_json_schema())}
"""
    payload = _ollama_json(prompt, ResumeTips.model_json_schema())
    if payload.get("rubric_id") != rubric["id"] or not isinstance(payload.get("tips"), list):
        raise ReviewError("The local review model returned incomplete resume tips.")
    tips = []
    seen_rule_ids = set()
    for raw_tip in payload["tips"]:
        try:
            tip = ResumeTip.model_validate(raw_tip)
        except ValidationError:
            continue
        if tip.rule_id not in allowed_rule_ids:
            continue
        if tip.rule_id in seen_rule_ids:
            continue
        if tip.status in {"improve", "looks_good"}:
            resolved_evidence = _semantic_resume_evidence(tip.resume_evidence, profile.redacted_text)
            if not resolved_evidence:
                continue
            tip.resume_evidence, tip.resume_evidence_level = resolved_evidence
        if not _has_quote(tip.job_evidence, f"{job.title}\n{job.description}"):
            continue
        if not _safe_recommendation(tip.recommendation, source_text):
            continue
        tips.append(tip)
        seen_rule_ids.add(tip.rule_id)
    return ResumeTips(rubric_id=rubric["id"], tips=tips)
