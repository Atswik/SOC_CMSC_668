from app.schemas import JobListing
from openjobdata_text_recipe_v2 import compact_job_text


class WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def decode(self, tokens, skip_special_tokens=True):
        return " ".join(tokens)


def test_long_posting_keeps_qualification_and_removes_embedded_image():
    description = (
        "About the Role " + "Build reliable services. " * 100
        + "Customer requirements for speed. " * 100
        + "Responsibilities " + "Design Python APIs. " * 100
        + "Qualifications Five years of Python backend experience required. "
        + "Work with SQL and cloud systems. " * 80
        + "[data:image/png;base64," + "A" * 1000 + "]"
    )
    job = JobListing(
        id="test", source="OpenJobData", title="Backend Engineer", company="Example",
        location="Remote", industries=[], job_types=[], description=description,
        source_url="https://example.com", published_at=None,
    )
    text = compact_job_text(job, WordTokenizer(), 512)
    assert "Five years of Python backend experience required" in text
    assert "Responsibilities" in text
    assert "base64" not in text
    assert len(text.split()) <= 512
