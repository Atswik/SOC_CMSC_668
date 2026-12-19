from __future__ import annotations

import re
from datetime import date
from difflib import SequenceMatcher

from .resume import detect_skills
from .schemas import CandidateProfile, HybridJobMatch, SemanticJobMatch

YEARS_MENTION = re.compile(
    r"\b(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)\s*(?:\+|plus)?\s+years?\b[^.\n;]*",
    re.IGNORECASE,
)
HYBRID_SKILL_BOOST = 0.03
YEAR_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
MONTHS = {name.lower(): number for number, name in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"), 1
)}
MONTHS.update({name[:3]: number for name, number in list(MONTHS.items())})
YEAR_COUNT = r"(?:\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"
REQUIRED_YEARS = re.compile(rf"\b({YEAR_COUNT})\s*(?:[-–—]\s*{YEAR_COUNT}\s*\+?|\+|plus)?\s+years?\b", re.IGNORECASE)
EXPERIENCE_CONTEXT = re.compile(
    r"\b(?:experience|building|developing|engineering|leadership|working|designing|shipping|required|minimum|qualifications)\b",
    re.IGNORECASE,
)
CANDIDATE_REQUIREMENT = re.compile(
    r"\b(?:require[ds]?|required|requirements?|qualifications?|n?minimum|must|need|you|your|candidate|ideal|looking for|at least)\b",
    re.IGNORECASE,
)
EXPLICIT_EXPERIENCE = re.compile(rf"\b({YEAR_COUNT})\s*(?:\+|plus)?\s+years?\b[^.\n]{{0,75}}\b(?:experience|development)\b", re.IGNORECASE)
MONTH_NAME = r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
DATE_TOKEN = rf"(?:(?:{MONTH_NAME})\.?\s+20\d{{2}}|(?:0?[1-9]|1[0-2])[/-]20\d{{2}})"
DATE_RANGE = re.compile(
    rf"(?<!\w)({DATE_TOKEN})\s*(?:[-–—]|\bto\b)\s*({DATE_TOKEN}|Present|Current|Now)\b",
    re.IGNORECASE,
)
OPEN_ENDED_DATE = re.compile(rf"(?im)(?<!\w){DATE_TOKEN}\s*[-–—]\s*$")
US_LOCATION = re.compile(r"(?<!\w)(?:United States(?: of America)?|USA|U\.S\.A?\.?|US)(?!\w)", re.IGNORECASE)


def _number(value: str) -> int:
    return int(value) if value.isdigit() else YEAR_WORDS[value.lower()]


def required_experience(text: str) -> int | None:
    requirements = []
    matches = list(REQUIRED_YEARS.finditer(text))
    alternative = set()
    for left, right in zip(matches, matches[1:]):
        between = text[left.end():right.start()]
        if len(between) < 100 and not re.search(r"[.\n;•]", between) and re.search(r"\bor\s*$", between, re.IGNORECASE):
            alternative.update((left.start(), right.start()))
    for match in matches:
        if match.start() in alternative:
            continue
        before = text[max(0, match.start() - 100):match.start()]
        after = text[match.end():match.end() + 90]
        clause_before = re.split(r"[.\n;•]", before)[-1]
        required_before = re.search(r"\b(?:n?minimum|at least|required|must|requires?)\b", clause_before[-80:], re.IGNORECASE)
        optional = r"\b(?:preferred|nice to have|bonus|vacation|benefits)\b"
        if re.search(optional, before[-35:], re.IGNORECASE) or (
            not required_before and re.search(optional, after[:45], re.IGNORECASE)
        ):
            continue
        if not EXPERIENCE_CONTEXT.search(text[max(0, match.start() - 45):match.end() + 80]):
            continue
        starts_clause = bool(re.search(r"(?:^|[.\n;•]|[-–—]\s)\s*$", before))
        heading = re.search(r"\b(?:education,\s*training,\s*and\s*experience|expected experience)\s*:?\s*$", before, re.IGNORECASE)
        requirements_heading = re.search(
            r"\b(?:(?:required|minimum) qualifications?|requirements?)\b",
            text[max(0, match.start() - 240):match.start()], re.IGNORECASE,
        )
        if not (CANDIDATE_REQUIREMENT.search(clause_before[-80:] + after[:45]) or starts_clause or heading or requirements_heading):
            continue  # Employer history is not an applicant requirement.
        requirements.append(_number(match.group(1)))
    return max(requirements) if requirements else None


def _month_index(value: str) -> int:
    numeric = re.fullmatch(r"(0?[1-9]|1[0-2])[/-](20\d{2})", value)
    if numeric:
        month, year = int(numeric.group(1)), int(numeric.group(2))
    else:
        named = re.fullmatch(r"([A-Za-z]+)\.?\s+(20\d{2})", value)
        assert named is not None
        month, year = MONTHS[named.group(1).lower()[:3]], int(named.group(2))
    return year * 12 + month - 1


def documented_experience(text: str, today: date | None = None) -> int | None:
    explicit = [_number(match.group(1)) * 12 for match in EXPLICIT_EXPERIENCE.finditer(text)]
    current = today or date.today()
    section = re.search(r"(?im)^\s*(?:(?:professional|work|employment|career)\s+)?(?:experience|history|employment)[^\w\n]*_*$", text)
    spans = []
    remaining = text[section.end():] if section else text
    next_section = re.search(r"(?im)^\s*(?:(?:academic|personal|selected)\s+)?(?:education|projects|skills|certifications|publications)[^\w\n]*_*$", remaining)
    work = remaining[:next_section.start()] if next_section else remaining
    if OPEN_ENDED_DATE.search(work):
        return max(explicit) if explicit else None
    # Without a heading, require multiple dated entries before treating them as work.
    if section or len(DATE_RANGE.findall(work)) >= 2:
        for match in DATE_RANGE.finditer(work):
            start = _month_index(match.group(1))
            end = (current.year * 12 + current.month if match.group(2).lower() in {"present", "current", "now"}
                   else _month_index(match.group(2)) + 1)
            if start < end <= current.year * 12 + current.month:
                spans.append((start, end))
    if spans:
        months = set().union(*(set(range(start, end)) for start, end in spans))
        explicit.append(len(months))
    return max(explicit) if explicit else None


def is_us_location(location: str) -> bool:
    return bool(US_LOCATION.search(location))


def experience_screen(profile: CandidateProfile, candidates: list[SemanticJobMatch]) -> list[SemanticJobMatch]:
    months = documented_experience(profile.redacted_text)
    if months is None:
        return candidates
    return [match for match in candidates if (required := required_experience(match.job.description)) is None or required * 12 <= months]


def deduplicate_matches(matches: list[SemanticJobMatch]) -> list[SemanticJobMatch]:
    """Keep one listing for substantially identical jobs at the same location."""
    seen: dict[tuple[str, str, str], list[str]] = {}
    unique = []
    for match in matches:
        job = match.job
        key = tuple(re.sub(r"\W+", " ", value.casefold()).strip() for value in (job.company, job.title, job.location))
        description = re.sub(r"\W+", " ", job.description.casefold()).strip()
        prior = seen.setdefault(key, [])
        if any(SequenceMatcher(None, description, other).ratio() >= 0.95 for other in prior):
            continue
        prior.append(description)
        unique.append(match)
    return unique


def experience_signals(text: str, limit: int = 2) -> list[str]:
    """Return short, literal duration mentions without inferring total experience."""
    signals = []
    for match in YEARS_MENTION.finditer(text):
        signal = " ".join(match.group(0).split()).strip(" ,:-")
        if signal and signal not in signals:
            signals.append(signal)
        if len(signals) == limit:
            break
    return signals


def add_skill_evidence(profile: CandidateProfile, matches: list[SemanticJobMatch]) -> list[SemanticJobMatch]:
    candidate_skills = set(profile.skills)
    resume_experience = experience_signals(profile.redacted_text)
    results: list[SemanticJobMatch] = []
    for match in matches:
        job_skills = set(detect_skills(f"{match.job.title} {match.job.description}"))
        results.append(
            SemanticJobMatch(
                job=match.job,
                semantic_score=match.semantic_score,
                matched_skills=sorted(candidate_skills & job_skills),
                possible_gaps=sorted(job_skills - candidate_skills),
                job_experience_signals=experience_signals(match.job.description),
                resume_experience_signals=resume_experience,
            )
        )
    return results


def hybrid_rerank(profile: CandidateProfile, candidates: list[SemanticJobMatch], limit: int) -> list[HybridJobMatch]:
    results: list[HybridJobMatch] = []
    for match in add_skill_evidence(profile, experience_screen(profile, candidates)):
        job_skills_count = len(match.matched_skills) + len(match.possible_gaps)
        coverage = len(match.matched_skills) / job_skills_count if job_skills_count else None
        # A small bounded boost keeps semantic retrieval as the dominant signal.
        score = match.semantic_score + HYBRID_SKILL_BOOST * coverage if coverage is not None else match.semantic_score
        results.append(
            HybridJobMatch(
                job=match.job,
                semantic_score=match.semantic_score,
                hybrid_score=score,
                matched_skills=match.matched_skills,
                possible_gaps=match.possible_gaps,
                job_experience_signals=match.job_experience_signals,
                resume_experience_signals=match.resume_experience_signals,
                skill_coverage=coverage,
            )
        )
    return deduplicate_matches(sorted(results, key=lambda result: result.hybrid_score, reverse=True))[:limit]
