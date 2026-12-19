from __future__ import annotations

from io import BytesIO
import re

import pymupdf
from docx import Document

SUPPORTED_EXTENSIONS = {".pdf", ".docx"}
SKILLS = (
    "Python",
    "FastAPI",
    "SQL",
    "Docker",
    "AWS",
    "Azure",
    "Java",
    "JavaScript",
    "TypeScript",
    "React",
    "Node.js",
    "NumPy",
    "Pandas",
    "Machine Learning",
)


class ResumeError(ValueError):
    pass


def extract_text(filename: str, content: bytes) -> str:
    extension = filename.lower().rsplit(".", 1)
    extension = f".{extension[1]}" if len(extension) == 2 else ""
    if extension not in SUPPORTED_EXTENSIONS:
        raise ResumeError("Only PDF and DOCX resumes are supported.")

    try:
        if extension == ".pdf":
            with pymupdf.open(stream=content, filetype="pdf") as document:
                text = "\n".join(page.get_text() for page in document)
        else:
            text = "\n".join(paragraph.text for paragraph in Document(BytesIO(content)).paragraphs)
    except Exception as error:
        raise ResumeError("The resume could not be read.") from error

    text = text.strip()
    if not text:
        raise ResumeError("The resume did not contain readable text.")
    return text


def redact_pii(text: str) -> str:
    text = re.sub(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", "[REDACTED EMAIL]", text)
    text = re.sub(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)", "[REDACTED PHONE]", text)
    return text


def detect_skills(text: str) -> list[str]:
    return [skill for skill in SKILLS if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", text, re.IGNORECASE)]
