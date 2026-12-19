"""Stage 14 step 1: unit edges the earlier suites left untested.

Parsers on awkward but legal input (UTF-16 and Windows-1252 text, fenced code, setext
headings, column tables, blank PDF pages), parsers on malformed input (encrypted,
truncated and fake files must raise ParseError, never crash), and readiness when a
store is broken (503 with the failing check, never a 500).
"""

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.ingestion import parsers
from app.ingestion.parsers import ParseError
from tests.doc_fixtures import make_docx, make_pdf

# ----------------------------------------------------------------- text decoding


def test_utf16_and_cp1252_text_decode():
    assert parsers.decode_text("Résumé ok".encode("utf-16")) == "Résumé ok"
    assert parsers.decode_text("naïve – dash".encode("cp1252")) == "naïve – dash"
    assert parsers.decode_text("\ufeffBOM text".encode("utf-8")) == "BOM text"


def test_undecodable_text_is_a_parse_error():
    with pytest.raises(ParseError):
        parsers.decode_text(b"\x81\x8d\x8f\x90\x9d" * 4)  # undefined in cp1252 and invalid UTF-8


# ------------------------------------------------------------------- markdown


def test_markdown_fenced_code_and_setext_headings():
    doc = parsers.parse_markdown(
        b"Overview\n========\n\nIntro line.\n\nDetails\n-------\n\n```\n# not a heading\n```\n\nEnd.\n"
    )
    headings = [(b.text, b.level) for b in doc.blocks if b.kind == "heading"]
    assert headings == [("Overview", 1), ("Details", 2)]
    assert doc.title == "Overview"
    assert not any(b.text == "not a heading" for b in doc.blocks if b.kind == "heading")
    assert any("# not a heading" in b.text for b in doc.blocks)


def test_markdown_table_drops_the_separator_row():
    doc = parsers.parse_markdown(b"# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nAfter.\n")
    table = next(b for b in doc.blocks if b.kind == "table")
    assert "---" not in table.text and table.text.count("\n") == 1


# ------------------------------------------------------------------------ PDF


def test_pdf_blank_page_is_a_warning_not_a_failure():
    doc = parsers.parse_pdf(make_pdf([["First page text here."], [], ["Third page text."]]))
    assert doc.page_count == 3
    assert any("page 2 has no extractable text" in w for w in doc.warnings)
    assert {b.page for b in doc.blocks} == {1, 3}


def test_pdf_column_spacing_becomes_a_table_with_a_warning():
    doc = parsers.parse_pdf(make_pdf([["Ratings", "Model    Rating", "TX-440    400 kW", "TX-450    450 kW"]]))
    table = next(b for b in doc.blocks if b.kind == "table")
    assert "TX-440 | 400 kW" in table.text
    assert any("column spacing" in w for w in doc.warnings)


def test_pdf_numbered_and_upper_case_headings():
    doc = parsers.parse_pdf(make_pdf([["1. Scope", "Applies to depots.", "", "2.1 Limits", "Two staff.", "", "NOTES"]]))
    assert [(b.text, b.level) for b in doc.blocks if b.kind == "heading"] == [
        ("1. Scope", 1),
        ("2.1 Limits", 2),
        ("NOTES", 1),
    ]


def test_encrypted_pdf_is_refused():
    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter()
    for page in PdfReader(io.BytesIO(make_pdf([["secret"]]))).pages:
        writer.add_page(page)
    writer.encrypt("pw")
    out = io.BytesIO()
    writer.write(out)
    with pytest.raises(ParseError, match="encrypted"):
        parsers.parse_pdf(out.getvalue())


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.4\n" + b"\x00" * 64,  # header, no body
        make_pdf([["cut short"]])[:120],  # truncated
        b"this is plain text pretending to be a PDF",
    ],
)
def test_malformed_pdf_is_a_parse_error(data):
    with pytest.raises(ParseError):
        parsers.parse(data, "application/pdf")


# ----------------------------------------------------------------------- DOCX


@pytest.mark.parametrize(
    "data",
    [
        b"PK\x03\x04 not really a zip",
        b"",
    ],
)
def test_malformed_docx_is_a_parse_error(data):
    with pytest.raises(ParseError):
        parsers.parse(data, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")


def test_docx_without_document_xml_is_a_parse_error():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/other.xml", "<x/>")
    with pytest.raises(ParseError, match="DOCX"):
        parsers.parse_docx(buf.getvalue())


def test_docx_title_from_core_properties():
    doc = parsers.parse_docx(make_docx([("h1", "Body heading"), ("p", "Text.")], title="Core Title"))
    assert doc.title == "Core Title"


def test_unsupported_media_type():
    with pytest.raises(ParseError, match="unsupported"):
        parsers.parse(b"x", "image/png")


# ------------------------------------------------------------------ readiness


class _Broken:
    def __getattr__(self, name):
        raise RuntimeError("store unreadable")


def test_ready_reports_broken_stores_as_503(monkeypatch):
    from app import dependencies
    from app.main import app

    class Service:
        graph_db = _Broken()
        vector_db = _Broken()

    class Ingestion:
        repos = _Broken()

    monkeypatch.setattr(dependencies, "peek_service", lambda: Service())
    monkeypatch.setattr(dependencies, "_ingestion", Ingestion())
    res = TestClient(app).get("/ready")
    assert res.status_code == 503
    checks = res.json()["checks"]
    assert checks["service"]["ok"] is False and "store unreadable" in checks["service"]["detail"]
    assert checks["metadata_db"]["ok"] is False and "RuntimeError" in checks["metadata_db"]["detail"]
