"""Select role, duties, and qualifications for one BGE job embedding."""

import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from app.job_index import load_embedding_model
from app.schemas import JobListing


IMAGE_DATA = re.compile(r"\[?data:image/[^;\s]+;base64,[A-Za-z0-9+/=]+\]?")
ROLE = re.compile(
    r"Job Overview|Job Summary|Position Overview|Role Overview|About the Role|"
    r"The role(?=\s+(?:We|We're|You))|Summary\s*:|"
    r"We(?: are|'re|’re) (?:seeking|looking for)", re.I,
)
DUTIES = re.compile(
    r"Essential Duties and Responsibilities|Essential Functions|Primary Job Responsibilities|"
    r"Key Responsibilities|Responsibilities|Key Duties|Duties\s*:|"
    r"What You(?:'|’)ll Do|What You Will Do|What You(?:'|’)ll Be Doing|What You Will Be Doing", re.I,
)
QUALIFICATIONS = re.compile(
    r"Experience, Skills & Qualifications|Experience and Qualifications|Education/Experience|"
    r"Primary Competencies Required|Your Technical Foundation\s*-\s*Required|"
    r"To be successful, you should have|What You Will Bring|"
    r"What You Bring(?: to the table)?|"
    r"What You(?:'|’)ll Bring|Who We(?:'|’)re Looking For|What We Look For|"
    r"The Ideal Candidate|Key Qualifications|Qualifications|Requirements", re.I,
)
QUALIFICATION_CUE = re.compile(
    r"\d+(?:[-–]\d+)?\+?\s+years? of experience|"
    r"to be considered|must have|bachelor(?:'|’)?s degree|board.certified", re.I,
)


def _anchor(pattern: re.Pattern, description: str, after: int = 0) -> int | None:
    for match in pattern.finditer(description, after):
        # A capitalized heading is less likely to be an ordinary use of "requirements".
        if match.group()[0].isupper():
            return match.start()
    return None


def compact_job_text(job: JobListing, tokenizer, max_length: int) -> str:
    description = IMAGE_DATA.sub(" ", job.description)
    prefix = f"Job title: {job.title}\nDescription: "
    budget = max_length - len(tokenizer.encode(prefix, add_special_tokens=False)) - 6
    if budget < 100:
        raise ValueError("Job title leaves too little room for the description")
    tokens = tokenizer.encode(description, add_special_tokens=False)
    if len(tokens) <= budget:
        return prefix + description

    role = _anchor(ROLE, description)
    duties = _anchor(DUTIES, description)
    qualifications = _anchor(QUALIFICATIONS, description)
    if qualifications is None:
        cue = QUALIFICATION_CUE.search(description, (role or 0) + 100)
        qualifications = cue.start() if cue else None
    second_qualification = None
    if qualifications is not None:
        second_qualification = _anchor(QUALIFICATIONS, description, qualifications + 1200)

    anchors = [("role", role if role is not None else 0)]
    if duties is not None:
        anchors.append(("duties", duties))
    if qualifications is not None:
        anchors.append(("qualifications", qualifications))
    if second_qualification is not None:
        anchors.append(("second_qualification", second_qualification))
    quotas = {"role": 110, "duties": 160, "qualifications": 230}
    if second_qualification is not None:
        quotas.update(role=90, duties=140, qualifications=160, second_qualification=100)
    if duties is None:
        quotas["role"] += quotas["duties"]
    if qualifications is None:
        quotas["role"] += quotas["qualifications"] // 2

    selected = set()
    for name, char_at in anchors:
        start = len(tokenizer.encode(description[:char_at], add_special_tokens=False))
        count = 0
        for position in range(start, len(tokens)):
            if position not in selected:
                selected.add(position)
                count += 1
            if count >= quotas[name] or len(selected) >= budget:
                break
    if len(selected) < budget:
        for position in range(len(tokens)):
            if len(selected) >= budget:
                break
            if position not in selected and (role is None or position >= len(tokenizer.encode(description[:role], add_special_tokens=False))):
                selected.add(position)

    positions = sorted(selected)
    spans = []
    start = end = positions[0]
    for position in positions[1:]:
        if position == end + 1:
            end = position
        else:
            spans.append(tokenizer.decode(tokens[start:end + 1], skip_special_tokens=True))
            start = end = position
    spans.append(tokenizer.decode(tokens[start:end + 1], skip_special_tokens=True))
    result = prefix + "\n".join(spans)
    while len(tokenizer.encode(result, add_special_tokens=True)) > max_length:
        result = tokenizer.decode(tokenizer.encode(result, add_special_tokens=False)[:-2], skip_special_tokens=True)
    return result


def main() -> None:
    source = json.loads(Path("evaluation/openjobdata_text_recipe_1000.json").read_text())
    output = Path("evaluation/openjobdata_text_recipe_v2_1000.json")
    if output.exists():
        raise FileExistsError(output)
    model = load_embedding_model()
    jobs = [JobListing(
        id=row["id"], source="OpenJobData", title=row["title"], company=row["company"],
        location="Not specified", industries=[], job_types=[], description=row["description"],
        source_url="https://example.com", published_at=None,
    ) for row in source["jobs"]]
    texts = [compact_job_text(job, model.tokenizer, model.max_seq_length) for job in jobs]
    lengths = [len(model.tokenizer.encode(text, add_special_tokens=True)) for text in texts]
    assert len(texts) == 1000 and max(lengths) <= model.max_seq_length
    profiles = json.loads(Path("evaluation/profiles.json").read_text())
    queries = [f"Candidate profile: {p['redacted_text']}\nSkills: {', '.join(p['skills'])}" for p in profiles]
    vectors = model.encode(queries, normalize_embeddings=True, convert_to_numpy=True)
    start = perf_counter()
    job_vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    seconds = perf_counter() - start
    scores = vectors @ job_vectors.T
    rankings = {}
    for profile, row in zip(profiles, scores):
        rankings[profile["id"]] = [{"row": int(i), "score": round(float(row[i]), 4)} for i in np.argsort(-row)[:10]]
    report = {"source": "evaluation/openjobdata_text_recipe_1000.json", "sample_jobs": 1000,
              "model": "BAAI/bge-small-en-v1.5", "over_limit": 0, "encode_seconds": round(seconds, 2),
              "rankings": rankings}
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "rankings"}, indent=2))


if __name__ == "__main__":
    main()
