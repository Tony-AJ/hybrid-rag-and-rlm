"""Stage 8 unit tests: validation, parsers, chunking, extraction, metadata store, vector store."""

import hashlib
import re

import pytest

from app.ingestion import chunking, extraction, parsers
from app.ingestion.embedding import EmbeddingMismatch, KBVectorStore
from app.ingestion.validation import UploadRejected, detect_media_type, safe_name
from app.storage.db import MIGRATIONS, Database
from app.storage.repos import Repos
from tests.doc_fixtures import make_docx, make_pdf

MB = 1024 * 1024
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


class FakeEmbedder:
    def __init__(self, model="fake-embed-1", dim=16):
        self.model, self.dim = model, dim

    def embed(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for word in re.findall(r"\w+", text.lower()):
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
            out.append(vec)
        return out


# ------------------------------------------------------------------ validation


def test_safe_name_strips_paths_and_controls():
    assert safe_name("../../etc/passwd.txt") == "passwd.txt"
    assert safe_name("C:\\Users\\x\\report.pdf") == "report.pdf"
    assert safe_name("bad\x00name?.md") == "bad_name_.md"
    with pytest.raises(UploadRejected):
        safe_name("..")


@pytest.mark.parametrize(
    "name,data,status",
    [
        ("x.exe", b"MZ", 415),
        ("x.pdf", b"hello", 415),
        ("x.docx", b"PK\x03\x04garbage", 415),
        ("x.txt", b"abc\x00def", 415),
        ("x.txt", b"", 400),
        ("x.txt", None, 413),
    ],
    ids=["exe", "fake-pdf", "fake-docx", "binary-text", "empty", "too-large"],
)
def test_detect_rejects(name, data, status):
    data = b"a" * (MB + 1) if data is None else data
    with pytest.raises(UploadRejected) as err:
        detect_media_type(name, data, MB)
    assert err.value.status == status


def test_detect_accepts_each_type():
    assert detect_media_type("a.pdf", make_pdf([["x"]]), MB) == "application/pdf"
    assert detect_media_type("a.docx", make_docx([("p", "x")]), MB) == DOCX
    assert detect_media_type("a.md", b"# T\n\ntext", MB) == "text/markdown"
    assert detect_media_type("a.TXT", "caf\u00e9".encode(), MB) == "text/plain"


# ------------------------------------------------------------------ parsers


def test_pdf_pages_headings_tables_title():
    pdf = make_pdf(
        [
            ["1 INTRODUCTION", "The Azure Line serves Harbour Row.", "", "2 Fleet", "Code   Name", "S400   Series 400"],
            [],
            ["3 Incidents", "Service incident 2026/01 was caused by a TX-440 fault."],
        ],
        title="Handbook",
    )
    doc = parsers.parse(pdf, "application/pdf")
    assert doc.title == "Handbook" and doc.page_count == 3
    assert "page 2 has no extractable text" in doc.warnings
    kinds = [(b.kind, b.page, b.section) for b in doc.blocks]
    assert ("heading", 1, "1 INTRODUCTION") in kinds
    assert ("table", 1, "2 Fleet") in kinds
    assert ("paragraph", 3, "3 Incidents") in kinds


def test_pdf_without_text_and_corrupt_pdf_fail():
    with pytest.raises(parsers.ParseError, match="no extractable text"):
        parsers.parse(make_pdf([[], []]), "application/pdf")
    with pytest.raises(parsers.ParseError):
        parsers.parse(b"%PDF-1.4 truncated", "application/pdf")


def test_docx_headings_sections_pages_tables():
    data = make_docx(
        [
            ("h1", "Wards"),
            ("pb", "Rowan Ward is in the North Wing."),
            ("h2", "Devices"),
            ("table", [["Code", "Name"], ["PM-6120", "Patient monitor"]]),
        ],
        title="Northvale",
    )
    doc = parsers.parse(data, DOCX)
    assert doc.title == "Northvale" and doc.page_count == 2
    table = next(b for b in doc.blocks if b.kind == "table")
    assert table.text == "Code | Name\nPM-6120 | Patient monitor"
    assert table.section == "Wards > Devices" and table.page == 2


def test_markdown_structure():
    md = b"# Guide\n\nIntro text.\n\n## Setup\n\nStep one.\nStill step one.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n"
    doc = parsers.parse(md, "text/markdown")
    assert doc.title == "Guide"
    assert [(b.kind, b.section) for b in doc.blocks] == [
        ("heading", "Guide"),
        ("paragraph", "Guide"),
        ("heading", "Guide > Setup"),
        ("paragraph", "Guide > Setup"),
        ("table", "Guide > Setup"),
    ]
    assert doc.blocks[3].text == "Step one. Still step one."
    assert doc.blocks[4].text == "A | B\n1 | 2"


def test_text_and_empty_text():
    doc = parsers.parse(b"First paragraph\nwraps.\n\n\nSecond.", "text/plain")
    assert [b.text for b in doc.blocks] == ["First paragraph wraps.", "Second."]
    with pytest.raises(parsers.ParseError):
        parsers.parse(b"   \n\n  ", "text/plain")


# ------------------------------------------------------------------ chunking


def long_doc(paragraphs=30):
    blocks = [parsers.Block("heading", "Part A", 1, "Part A", 1)]
    for i in range(paragraphs):
        blocks.append(
            parsers.Block("paragraph", f"Sentence {i} about the TX-440 inverter. It runs for {i} minutes.", 1, "Part A")
        )
    blocks.append(parsers.Block("heading", "Part B", 2, "Part B", 1))
    blocks.append(parsers.Block("paragraph", "Short closing note.", 2, "Part B"))
    return parsers.ParsedDocument("T", blocks, 2)


def test_chunks_bounded_sectioned_and_overlapping():
    chunks = chunking.chunk_document(long_doc(), "doc_1", 200, 40)
    assert all(len(c.text) <= 200 for c in chunks)
    assert {c.section for c in chunks} == {"Part A", "Part B"}
    assert chunks[-1].text == "Short closing note." and chunks[-1].page == 2  # no section crossing
    a = [c for c in chunks if c.section == "Part A"]
    assert len(a) > 3
    for prev, nxt in zip(a, a[1:], strict=False):
        assert nxt.text.split(" ")[0] in prev.text  # overlap carried over


def test_chunk_ids_stable_and_offsets_point_at_text():
    doc = long_doc()
    first = chunking.chunk_document(doc, "doc_1", 200, 0)
    again = chunking.chunk_document(doc, "doc_1", 200, 0)
    assert [c.id for c in first] == [c.id for c in again]
    assert len({c.id for c in first}) == len(first)
    full = chunking.blocks_text(doc.blocks)
    for c in first:
        assert full[c.char_start : c.char_end].replace("\n\n", " ") == c.text


def test_short_doc_single_chunk_and_long_word():
    doc = parsers.ParsedDocument("t", [parsers.Block("paragraph", "Tiny.")])
    assert [c.text for c in chunking.chunk_document(doc, "d", 100, 10)] == ["Tiny."]
    token = "".join(str(i) for i in range(120))  # one 250-character "word"
    doc = parsers.ParsedDocument("t", [parsers.Block("paragraph", token)])
    chunks = chunking.chunk_document(doc, "d", 100, 0)
    assert [len(c.text) for c in chunks] == [100, 100, len(token) - 200]
    assert "".join(c.text for c in chunks) == token


def test_duplicates_and_empty_removed():
    blocks = [parsers.Block("paragraph", t, None, "S") for t in ("Same text here.", "", "Same text here.")]
    blocks.insert(1, parsers.Block("heading", "S2", None, "S2", 1))
    chunks = chunking.chunk_document(parsers.ParsedDocument("t", blocks), "d", 100, 10)
    assert [c.text for c in chunks] == ["Same text here."]


def test_table_rows_split_with_header():
    rows = ["Code | Name"] + [f"X-{i:03d} | Device number {i}" for i in range(20)]
    doc = parsers.ParsedDocument("t", [parsers.Block("table", "\n".join(rows), 1, "Devices")])
    chunks = chunking.chunk_document(doc, "d", 120, 0)
    assert len(chunks) > 1
    assert all(c.kind == "table" and c.text.startswith("Code | Name\n") and len(c.text) <= 120 for c in chunks)


def test_bad_chunk_settings():
    with pytest.raises(ValueError):
        chunking.chunk_document(long_doc(), "d", 100, 100)


# ------------------------------------------------------------------ extraction


CHUNKS = [
    {
        "id": "c1",
        "text": "Maintenance procedure MP-101 applies to the TX-440 traction inverter. The Azure Line serves "
        "Harbour Row, Kestrel Green and Alder Vale. Service incident 2026/01 was caused by a TX-440 fault.",
    },
    {"id": "c2", "text": "Rowan Ward is located in the North Wing. The PM-6120 is maintained by Clinical Engineering."},
]


def rel_set(result, relation=None):
    return {
        (r["subject"]["name"], r["relation"], r["object"]["name"])
        for r in result["relations"]
        if relation is None or r["relation"] == relation
    }


def test_rule_extractor_entities_and_typed_relations():
    result = extraction.RuleExtractor().extract(CHUNKS)
    names = {(e["type"], e["name"]) for e in result["entities"]}
    assert {
        ("identifier", "MP-101"),
        ("identifier", "2026/01"),
        ("line", "Azure Line"),
        ("ward", "Rowan Ward"),
    } <= names
    assert ("name", "Harbour Row") in names and not any("and" in n for _, n in names)
    typed = rel_set(result)
    assert ("MP-101", "applies_to", "TX-440") in typed
    assert {("Azure Line", "serves", s) for s in ("Harbour Row", "Kestrel Green", "Alder Vale")} <= typed
    assert ("2026/01", "caused_by", "TX-440") in typed
    assert ("Rowan Ward", "located_in", "North Wing") in typed
    assert ("PM-6120", "maintained_by", "Clinical Engineering") in typed
    assert all(r["confidence"] in (0.3, 0.6) and r["chunk_id"] in ("c1", "c2") for r in result["relations"])


def test_verify_marks_relations_the_text_does_not_state():
    class FakeProvider:
        def generate(self, prompt):
            return (
                'Here: {"entities": [{"name": "TX-440", "type": "Equipment"}, {"name": "MP-101", "type": "procedure"}],'
                ' "relations": [{"subject": "MP-101", "relation": "applies to", "object": "TX-440",'
                ' "evidence": "Maintenance procedure MP-101 applies to the TX-440 traction inverter."},'
                ' {"subject": "MP-101", "relation": "replaces", "object": "MP-999", "evidence": "MP-101 replaces MP-999."}]}'
            )

    result = extraction.LLMExtractor(FakeProvider()).extract(CHUNKS[:1])
    counts = extraction.verify(result, CHUNKS[:1])
    assert counts == {"supported": 1, "unsupported": 1}
    status = {r["relation"]: r["verification"] for r in result["relations"]}
    assert status == {"applies_to": "supported", "replaces": "unsupported"}
    mp999 = next(e for e in result["entities"] if e["name"] == "MP-999")
    assert mp999["chunks"] == []  # the text never mentions it
    assert extraction.LLMExtractor.parse("no json") == {"entities": [], "relations": []}


def test_identifier_patterns_match_idx_1_1():
    from rlm import id_retrieval as idx10
    from rlm import id_retrieval_v11 as idx11

    assert extraction.IDENTIFIER.pattern == idx10.IDENTIFIER.pattern
    assert extraction.REFERENCE.pattern == idx11.REFERENCE.pattern


def test_normalise():
    assert extraction.normalise("The  Azure\u00a0Line") == "azure line"
    assert extraction.normalise("TX\u2013440") == "tx-440"


# ------------------------------------------------------------------ metadata store


@pytest.fixture
def repos():
    return Repos(Database("sqlite:///:memory:"))


def test_migrations_idempotent(tmp_path):
    url = f"sqlite:///{(tmp_path / 'm.sqlite3').as_posix()}"
    db = Database(url)
    assert db.schema_version() == len(MIGRATIONS) == 8
    db.close()
    db = Database(url)
    assert db.schema_version() == len(MIGRATIONS) == 8


def test_jobs_claim_finish_recover(repos):
    kb = repos.kbs.create("kb", "m", 4)
    doc = repos.documents.create(
        kb_id=kb["id"], filename="a.txt", media_type="text/plain", size_bytes=1, sha256="h", stored_path=""
    )
    job = repos.jobs.create(doc["id"], "ingest")
    claimed = repos.jobs.claim_next()
    assert claimed["id"] == job["id"] and claimed["status"] == "processing" and claimed["attempts"] == 1
    assert repos.jobs.claim_next() is None
    assert repos.jobs.recover() == [job["id"]]
    assert repos.jobs.claim_next()["attempts"] == 2
    repos.jobs.finish(claimed, "completed", metrics={"chunks": 3})
    assert repos.jobs.get(job["id"])["metrics"] == {"chunks": 3}
    events = [e["event"] for e in repos.jobs.history(doc["id"])]
    assert events == ["queued", "started", "requeued", "started", "completed"]


def test_duplicate_hash_rejected_by_schema(repos):
    kb = repos.kbs.create("kb", "m", 4)
    fields = dict(kb_id=kb["id"], filename="a.txt", media_type="text/plain", size_bytes=1, sha256="h", stored_path="")
    repos.documents.create(**fields)
    with pytest.raises(Exception, match="UNIQUE"):
        repos.documents.create(**fields)


# ------------------------------------------------------------------ vector store


def test_vector_store_refuses_model_mix_and_bad_dims(tmp_path):
    store = KBVectorStore(str(tmp_path / "chroma"))
    store.add("kb1", FakeEmbedder(), ["a", "b"], ["alpha text", "beta text"], [{"o": 0}, {"o": 1}])
    assert store.count("kb1") == 2
    with pytest.raises(EmbeddingMismatch):
        store.add("kb1", FakeEmbedder(model="other"), ["c"], ["gamma"], [{"o": 2}])

    class Short(FakeEmbedder):
        def embed(self, texts):
            return [v[:-1] for v in super().embed(texts)]

    with pytest.raises(EmbeddingMismatch):
        store.add("kb2", Short(), ["c"], ["gamma"], [{"o": 2}])
    assert store.delete("kb1", ["a"]) == 1
    assert store.query("kb1", FakeEmbedder(), "beta", 3)[0]["id"] == "b"
