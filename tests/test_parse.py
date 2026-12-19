"""Tests for parse.extract_text and the sample data (Member 4)."""

import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from parse import extract_text  # noqa: E402

SAMPLES = ROOT / "samples"


class FakeUpload(io.BytesIO):
    """Mimics a Streamlit UploadedFile: bytes plus a .name attribute."""

    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name


def sample_upload(filename: str) -> FakeUpload:
    return FakeUpload(filename, (SAMPLES / filename).read_bytes())


# ---------------------------------------------------------------- success cases
def test_text_pdf_parses():
    text = extract_text(sample_upload("report_submission.pdf"))
    assert "Author: Ayesha Khan" in text
    assert "Internet of Things" in text


def test_txt_parses():
    text = extract_text(sample_upload("freelance_brief.txt"))
    assert "Sunrise Bakery" in text


def test_md_parses_and_keeps_markdown_syntax():
    text = extract_text(FakeUpload("notes.md", b"# Title\n\n- item one\n- item two\n"))
    assert text.startswith("# Title")
    assert "- item one" in text


def test_py_parses_and_is_not_executed():
    text = extract_text(FakeUpload("evil.py", b"raise SystemExit('should never run')\n"))
    assert "SystemExit" in text


def test_extension_is_case_insensitive():
    assert extract_text(FakeUpload("NOTES.TXT", b"hello world")) == "hello world"


def test_utf8_bom_is_removed():
    assert extract_text(FakeUpload("a.txt", b"\xef\xbb\xbfhello")) == "hello"


def test_windows_line_endings_are_normalised():
    assert extract_text(FakeUpload("a.txt", b"a\r\nb\r\nc")) == "a\nb\nc"


def test_non_ascii_text_is_preserved():
    assert "caf\u00e9" in extract_text(FakeUpload("a.txt", "caf\u00e9 menu".encode("utf-8")))


def test_file_can_be_read_again_after_parsing():
    upload = FakeUpload("a.txt", b"hello")
    extract_text(upload)
    assert upload.read() == b"hello"


def test_filename_attribute_is_accepted():
    class Obj(io.BytesIO):
        filename = "a.txt"

    assert extract_text(Obj(b"hello")) == "hello"


@pytest.mark.parametrize(
    "filename",
    [
        "report_brief.pdf",
        "report_submission.pdf",
        "lab_brief.txt",
        "lab_submission.py",
        "freelance_brief.txt",
        "freelance_submission.txt",
    ],
)
def test_all_sample_files_parse(filename):
    assert len(extract_text(sample_upload(filename)).strip()) > 100


# ---------------------------------------------------------------- error cases
def test_unsupported_extension_gives_friendly_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(FakeUpload("slides.pptx", b"data"))


def test_missing_extension_gives_friendly_error():
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(FakeUpload("README", b"data"))


@pytest.mark.parametrize("name", ["a.txt", "a.md", "a.py", "a.pdf"])
def test_empty_file_gives_friendly_error(name):
    with pytest.raises(ValueError, match="empty"):
        extract_text(FakeUpload(name, b""))


def test_whitespace_only_file_gives_friendly_error():
    with pytest.raises(ValueError, match="empty"):
        extract_text(FakeUpload("a.txt", b"  \n\t \n"))


def test_bad_encoding_gives_friendly_error():
    with pytest.raises(ValueError, match="UTF-8"):
        extract_text(FakeUpload("a.txt", b"\xff\xfe\x00bad\x80"))


def test_scanned_image_only_pdf_gives_helpful_message():
    from pypdf import PdfWriter

    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)  # a page with no text layer
    writer.write(buffer)
    with pytest.raises(ValueError, match="scanned|image-only"):
        extract_text(FakeUpload("scan.pdf", buffer.getvalue()))


def test_corrupted_pdf_gives_friendly_error():
    with pytest.raises(ValueError, match="could not be read as a PDF"):
        extract_text(FakeUpload("broken.pdf", b"this is not really a pdf"))


def test_password_protected_pdf_gives_friendly_error():
    from pypdf import PdfWriter

    buffer = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.encrypt("secret")
    writer.write(buffer)
    with pytest.raises(ValueError, match="password"):
        extract_text(FakeUpload("locked.pdf", buffer.getvalue()))


def test_file_without_name_gives_friendly_error():
    with pytest.raises(ValueError, match="file name"):
        extract_text(io.BytesIO(b"hello"))


def test_oversized_file_gives_friendly_error(monkeypatch):
    import parse

    assert parse.MAX_FILE_BYTES == 200 * 1024 * 1024  # 200 MB per file
    monkeypatch.setattr(parse, "MAX_FILE_BYTES", 1024)  # keep the test light
    with pytest.raises(ValueError, match="too large"):
        extract_text(FakeUpload("big.txt", b"a" * 2048))


def test_error_messages_never_contain_tracebacks_or_paths():
    with pytest.raises(ValueError) as info:
        extract_text(FakeUpload("broken.pdf", b"nope"))
    message = str(info.value)
    assert "Traceback" not in message and "/home/" not in message


# ---------------------------------------------------------------- sample data
def test_sample_files_exist():
    expected = [
        "report_brief.pdf", "report_submission.pdf",
        "lab_brief.txt", "lab_submission.py",
        "freelance_brief.txt", "freelance_submission.txt",
        "expected.md", "mock_report.json", "cached_report.json",
    ]
    for name in expected:
        assert (SAMPLES / name).is_file(), f"missing samples/{name}"


@pytest.mark.parametrize("filename", ["mock_report.json", "cached_report.json"])
def test_report_json_validates_against_schema(filename):
    schemas = pytest.importorskip("schemas", reason="schemas.py (Member 1) not in repo yet")
    report = schemas.Report.model_validate_json((SAMPLES / filename).read_text(encoding="utf-8"))
    assert report.met + report.partial + report.missing == len(report.rubric.criteria)
    ids = [c.id for c in report.rubric.criteria]
    assert sorted(v.criterion_id for v in report.verdicts) == sorted(ids)
    for verdict in report.verdicts:
        if verdict.status == "missing":
            assert verdict.evidence is None
        if verdict.status in ("partial", "missing"):
            assert verdict.fix


def test_cached_report_quotes_exist_in_submission():
    """Every verified quote in cached_report.json must really appear in the submission."""
    import json
    import re

    def norm(s):
        return re.sub(r"\s+", " ", s).casefold().strip()

    submission = norm(extract_text(sample_upload("report_submission.pdf")))
    data = json.loads((SAMPLES / "cached_report.json").read_text(encoding="utf-8"))
    for verdict in data["verdicts"]:
        if verdict["evidence"]:
            assert verdict["evidence_verified"] is True
            assert norm(verdict["evidence"]) in submission


def test_mock_report_contains_an_unverified_example_for_ui():
    import json

    data = json.loads((SAMPLES / "mock_report.json").read_text(encoding="utf-8"))
    assert any(v["evidence"] and not v["evidence_verified"] for v in data["verdicts"])
