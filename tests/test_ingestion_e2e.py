"""Stage 8 end-to-end: upload -> parse -> chunks -> Chroma -> graph, lifecycle, API and worker."""

import time

import pytest
from fastapi.testclient import TestClient

from app import dependencies
from app.ingestion import extraction
from app.ingestion.embedding import HuggingFaceEmbedder, KBVectorStore
from app.ingestion.service import Conflict, IngestionService
from app.storage.db import Database
from app.storage.repos import Repos
from tests.doc_fixtures import make_docx, make_pdf
from tests.test_ingestion import FakeEmbedder

HANDBOOK = make_pdf(
    [
        [
            "1 MAINTENANCE",
            "Maintenance procedure MP-101 applies to the TX-440 traction inverter.",
            "Maintenance procedure MP-102 applies to the TX-440 traction inverter.",
            "",
            "2 NETWORK",
            "The Azure Line serves Harbour Row, Kestrel Green and Alder Vale.",
        ],
        ["3 INCIDENTS", "Service incident 2026/01 was caused by a TX-440 fault at Harbour Row."],
    ],
    title="Meridian handbook",
)
WARDS = make_docx(
    [("h1", "Wards"), ("p", "Rowan Ward is located in the North Wing."), ("p", "The TX-440 is not used here.")]
)


def build(tmp_path, embedder=None, chunk_size=400, db=None):
    return IngestionService(
        repos=Repos(db or Database(f"sqlite:///{(tmp_path / 'app.sqlite3').as_posix()}")),
        vectors=KBVectorStore(str(tmp_path / "kb_chroma")),
        embedder=embedder or FakeEmbedder(),
        extractor_factory=extraction.RuleExtractor,
        upload_dir=str(tmp_path / "uploads"),
        max_upload_bytes=5 * 1024 * 1024,
        chunk_size=chunk_size,
        chunk_overlap=40,
    )


def test_pdf_to_chunks_chroma_and_graph(tmp_path):
    svc = build(tmp_path)
    doc, job, duplicate = svc.upload("handbook.pdf", HANDBOOK)
    assert not duplicate and doc["status"] == "pending" and job["status"] == "pending"
    assert svc.run_pending() == 1

    doc = svc.document(doc["id"])
    assert doc["status"] == "completed", doc["error"]
    assert doc["title"] == "Meridian handbook" and doc["page_count"] == 2
    assert doc["parser_version"] and doc["embedding_model"] == "fake-embed-1"
    chunks = svc.chunks(doc["id"])
    assert len(chunks) == doc["chunk_count"] == svc.vectors.count(doc["kb_id"])
    stored = svc.vectors.get(doc["kb_id"], [c["id"] for c in chunks])
    assert sorted(stored["ids"]) == sorted(c["id"] for c in chunks)
    assert all(m["document_id"] == doc["id"] for m in stored["metadatas"])
    assert {c["page"] for c in chunks} == {1, 2}

    # every chunk carries its typed relations with provenance (R3)
    relations = [r for c in chunks for r in c["relations"]]
    typed = {(r["subject"], r["relation"], r["object"]) for r in relations}
    assert {("MP-101", "applies_to", "TX-440"), ("MP-102", "applies_to", "TX-440")} <= typed
    assert ("2026/01", "caused_by", "TX-440") in typed
    assert all(r["verification"] == "supported" for r in relations)

    # exact-identifier index (R4)
    hits = svc.lookup(doc["kb_id"], "2026/01")
    assert len(hits) == 1 and hits[0]["page"] == 2
    assert len(svc.lookup(doc["kb_id"], "tx-440")) >= 2

    metrics = svc.repos.jobs.get(job["id"])["metrics"]
    assert metrics["chunks"] == len(chunks) and metrics["embedding"]["chunks"] == len(chunks)
    assert set(metrics["timings_ms"]) >= {"parse", "chunk", "embed", "extract", "verify", "store_graph"}


def test_duplicate_upload_returns_existing(tmp_path):
    svc = build(tmp_path)
    first, _, _ = svc.upload("a.pdf", HANDBOOK)
    again, job, duplicate = svc.upload("renamed.pdf", HANDBOOK)
    assert duplicate and again["id"] == first["id"] and job is not None
    assert len(svc.repos.documents.list()) == 1


def test_delete_removes_only_what_the_document_supports(tmp_path):
    svc = build(tmp_path)
    a, _, _ = svc.upload("handbook.pdf", HANDBOOK)
    b, _, _ = svc.upload("wards.docx", WARDS)
    svc.run_pending()
    kb = a["kb_id"]
    before = svc.repos.kbs.stats(kb)
    tx = [e for e in svc.repos.graph.entities(kb) if e["normalized"] == "tx-440"]
    assert len(tx) == 1 and tx[0]["mentions"] >= 3

    summary = svc.delete(a["id"])
    assert summary["chunks_removed"] == summary["vectors_removed"] > 0
    after = svc.repos.kbs.stats(kb)
    assert after["documents"] == 1 and after["chunks"] == svc.vectors.count(kb) < before["chunks"]
    names = {e["normalized"] for e in svc.repos.graph.entities(kb)}
    assert "tx-440" in names  # still mentioned by the wards document
    assert "mp-101" not in names and "azure line" not in names  # nothing supports them any more
    assert all(r["document_id"] == b["id"] for r in svc.repos.graph.relations(kb))
    events = [e["event"] for e in svc.repos.jobs.history(a["id"])]
    assert events[0] == "queued" and events[-1] == "document_deleted"  # history kept
    assert not list((tmp_path / "uploads" / kb).glob(f"{a['id']}*"))


def test_failure_is_recorded_and_retry_works(tmp_path):
    svc = build(tmp_path)
    blank = make_pdf([[], []])
    doc, job, _ = svc.upload("scan.pdf", blank)
    svc.run_pending()
    doc = svc.document(doc["id"])
    assert doc["status"] == "failed" and "no extractable text" in doc["error"]
    assert svc.repos.jobs.get(job["id"])["status"] == "failed"
    assert svc.chunks(doc["id"]) == [] and svc.vectors.count(doc["kb_id"]) == 0

    pending, _, _ = svc.upload("ok.pdf", HANDBOOK)
    with pytest.raises(Conflict):
        svc.retry(pending["id"])  # only failed documents can be retried
    retry_job = svc.retry(doc["id"])
    assert retry_job["kind"] == "retry"
    svc.run_pending()
    assert svc.document(doc["id"])["status"] == "failed"
    assert [j["kind"] for j in svc.repos.jobs.for_document(doc["id"])] == ["ingest", "retry"]


def test_reingest_is_idempotent_and_detects_stale_versions(tmp_path):
    svc = build(tmp_path)
    doc, _, _ = svc.upload("handbook.pdf", HANDBOOK)
    svc.run_pending()
    ids = [c["id"] for c in svc.chunks(doc["id"], with_relations=False)]
    relations = len(svc.repos.graph.relations(doc["kb_id"]))
    with pytest.raises(Conflict, match="up to date"):
        svc.reingest(doc["id"])
    svc.reingest(doc["id"], force=True)
    svc.run_pending()
    assert [c["id"] for c in svc.chunks(doc["id"], with_relations=False)] == ids  # stable ids
    assert svc.vectors.count(doc["kb_id"]) == len(ids)  # no duplicates
    assert len(svc.repos.graph.relations(doc["kb_id"])) == relations

    # A new chunk size makes the document stale; re-ingest is then allowed without force.
    smaller = build(tmp_path, chunk_size=120, db=svc.repos.db)
    stale = smaller.stale(smaller.document(doc["id"]))
    assert stale == ["chunker_version"]
    smaller.reingest(doc["id"])
    smaller.run_pending()
    assert len(smaller.chunks(doc["id"])) > len(ids)
    assert smaller.vectors.count(doc["kb_id"]) == len(smaller.chunks(doc["id"]))


def test_crash_recovery_requeues(tmp_path):
    svc = build(tmp_path)
    doc, job, _ = svc.upload("handbook.pdf", HANDBOOK)
    svc.repos.jobs.claim_next()  # the process "dies" here
    assert svc.repos.jobs.recover() == [job["id"]]
    svc.run_pending()
    assert svc.document(doc["id"])["status"] == "completed"


# ------------------------------------------------------------------ API and worker


@pytest.fixture
def client(tmp_path):
    from app.main import app

    svc = build(tmp_path)
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    yield TestClient(app), svc
    app.dependency_overrides.pop(dependencies.get_ingestion, None)


def test_api_lifecycle(client):
    http, svc = client
    kb = http.post("/knowledge-bases", json={"name": "transit"}).json()
    assert http.post("/knowledge-bases", json={"name": "transit"}).status_code == 409

    r = http.post("/documents", files={"file": ("handbook.pdf", HANDBOOK, "application/pdf")}, data={"kb_id": kb["id"]})
    assert r.status_code == 202, r.text
    doc_id, job_id = r.json()["document"]["id"], r.json()["job"]["id"]
    assert http.get(f"/jobs/{job_id}").json()["status"] == "pending"
    svc.run_pending()
    assert http.get(f"/jobs/{job_id}").json()["status"] == "completed"

    dup = http.post("/documents", files={"file": ("x.pdf", HANDBOOK, "application/pdf")}, data={"kb_id": kb["id"]})
    assert dup.status_code == 200 and dup.json()["duplicate"] is True

    detail = http.get(f"/documents/{doc_id}").json()
    assert detail["status"] == "completed" and detail["stale"] == [] and len(detail["jobs"]) == 1
    chunks = http.get(f"/documents/{doc_id}/chunks").json()
    assert chunks["count"] > 0 and any(c["relations"] for c in chunks["chunks"])
    stats = http.get(f"/knowledge-bases/{kb['id']}").json()["stats"]
    assert stats["chunks"] == stats["vectors"] == chunks["count"]
    assert http.get(f"/knowledge-bases/{kb['id']}/lookup", params={"identifier": "MP-102"}).json()["count"] == 1
    graph = http.get(f"/knowledge-bases/{kb['id']}/graph", params={"verified_only": True}).json()
    assert graph["totals"]["relations"] > 0

    assert http.post(f"/documents/{doc_id}/retry").status_code == 409
    assert http.post(f"/documents/{doc_id}/reingest").status_code == 409
    assert http.post(f"/documents/{doc_id}/reingest", params={"force": True}).status_code == 202
    svc.run_pending()
    assert http.delete(f"/documents/{doc_id}").status_code == 200
    assert http.get(f"/documents/{doc_id}").status_code == 404
    assert http.get(f"/documents/{doc_id}/history").status_code == 404


@pytest.mark.parametrize(
    "name,data,status",
    [("evil.exe", b"MZ", 415), ("fake.pdf", b"not a pdf", 415), ("empty.txt", b"", 400)],
    ids=["exe", "fake-pdf", "empty"],
)
def test_api_rejects_bad_uploads(client, name, data, status):
    http, _ = client
    r = http.post("/documents", files={"file": (name, data, "application/octet-stream")})
    assert r.status_code == status
    assert r.json()["error"]["message"]


def test_api_unknown_ids(client):
    http, _ = client
    assert http.get("/documents/doc_missing").status_code == 404
    assert http.get("/jobs/job_missing").status_code == 404
    assert (
        http.post(
            "/documents", files={"file": ("a.txt", b"hello there", "text/plain")}, data={"kb_id": "kb_missing"}
        ).status_code
        == 404
    )


def test_worker_processes_uploads(tmp_path):
    from app.ingestion.worker import Worker

    svc = build(tmp_path)
    worker = Worker(svc, poll_s=0.2)
    worker.start()
    try:
        doc, _, _ = svc.upload("notes.md", b"# Notes\n\nThe Azure Line serves Harbour Row.\n")
        deadline = time.time() + 20
        while svc.document(doc["id"])["status"] not in ("completed", "failed") and time.time() < deadline:
            time.sleep(0.05)
        assert svc.document(doc["id"])["status"] == "completed"
    finally:
        worker.stop()
    assert not worker.running


def test_real_embedding_model_end_to_end(tmp_path):
    """The research embedding model, so retrieval over an ingested PDF finds the right chunk."""
    embedder = HuggingFaceEmbedder("sentence-transformers/all-MiniLM-L6-v2", 384)
    svc = build(tmp_path, embedder=embedder, chunk_size=120)
    doc, _, _ = svc.upload("handbook.pdf", HANDBOOK)
    svc.run_pending()
    assert svc.document(doc["id"])["status"] == "completed"
    hits = svc.vectors.query(doc["kb_id"], embedder, "What caused service incident 2026/01?", 2)
    assert "2026/01" in hits[0]["text"]
