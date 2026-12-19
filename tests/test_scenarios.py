"""Stage 14 step 3: end-to-end product scenarios over the /v1 HTTP API.

Covers the eleven scenarios in ROADMAP_REMAINING.md:
1. One PDF and a factual question
2. A cross-document question
3. A multi-hop question
4. A question with no evidence
5. Conflicting documents
6. Delete a document, then confirm it is gone from retrieval
7. Updated document version (new version replaces the old one only once it completes)
8. Long document
9. Malformed file
10. Concurrent uploads and questions
11. Provider outage (with and without fallback)
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app import auth, dependencies
from app.config import get_settings
from app.ingestion import extraction
from app.ingestion.embedding import KBVectorStore
from app.ingestion.service import IngestionService
from app.llm import providers
from app.llm.providers import FallbackProvider, MockProvider
from app.main import app
from app.routers import me as me_router
from app.storage.db import Database
from app.storage.repos import Repos
from tests.doc_fixtures import make_docx, make_pdf
from tests.test_auth import BOOT, bearer, make_key
from tests.test_checks_kb import RATING_A, RATING_B
from tests.test_ingestion import FakeEmbedder


class _DownProvider:
    def __init__(self, exc: Exception):
        self.name, self.model = "down", "down-1"
        self.exc = exc

    def generate(self, *args, **kwargs):
        raise self.exc

    def health(self):
        return {"ok": False, "provider": self.name, "error": str(self.exc)}

    def describe(self):
        return {"provider": self.name, "model": self.model}


@pytest.fixture
def env(tmp_path, monkeypatch):
    svc = IngestionService(
        repos=Repos(Database(f"sqlite:///{(tmp_path / 'app.sqlite3').as_posix()}")),
        vectors=KBVectorStore(str(tmp_path / "kb_chroma")),
        embedder=FakeEmbedder(dim=256),
        extractor_factory=extraction.RuleExtractor,
        upload_dir=str(tmp_path / "uploads"),
        max_upload_bytes=5 * 1024 * 1024,
        chunk_size=400,
        chunk_overlap=40,
    )
    settings = dataclasses.replace(
        get_settings(),
        auth_enabled=True,
        enable_debug_routes=True,
        rate_limit_per_min=0,
        rate_limit_model_per_min=0,
    )
    monkeypatch.setattr(auth, "get_settings", lambda: settings)
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    monkeypatch.setattr(me_router, "get_settings", lambda: settings)
    monkeypatch.setattr(auth, "bootstrap_key", lambda: BOOT)
    auth.LIMITER.reset()

    state = {"llm": MockProvider(script=["ANSWER: Not configured."])}
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: state["llm"]

    http = TestClient(app)
    kb = http.post("/v1/knowledge-bases", json={"name": "ops"}, headers=bearer(BOOT)).json()
    yield http, svc, kb["id"], state
    auth.LIMITER.reset()
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def _upload(http, kb_id, name, data, content_type="application/octet-stream", headers=None, replaces=None):
    form = {"kb_id": kb_id}
    if replaces is not None:
        form["replaces"] = replaces
    return http.post(
        "/v1/documents",
        data=form,
        files={"file": (name, data, content_type)},
        headers=headers or bearer(BOOT),
    )


def _ask(http, kb_id, question, headers=None):
    return http.post(f"/v1/kb/{kb_id}/ask", json={"question": question}, headers=headers or bearer(BOOT))


def _search(http, kb_id, query, headers=None):
    return http.post("/v1/retrieval/search", json={"kb_id": kb_id, "query": query}, headers=headers or bearer(BOOT))


def test_single_pdf_factual_question(env):
    http, svc, kb_id, state = env
    pdf = make_pdf(
        [
            [
                "1 MAINTENANCE",
                "Maintenance procedure MP-101 applies to the TX-440 traction inverter.",
            ]
        ],
        title="Inverter guide",
    )
    up = _upload(http, kb_id, "guide.pdf", pdf, "application/pdf")
    assert up.status_code == 202 and up.json()["document"]["version"] == 1
    assert svc.run_pending() == 1

    state["llm"] = MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."])
    res = _ask(http, kb_id, "Which procedure applies to the TX-440?")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "answered"
    assert "MP-101" in body["answer"] and body["citations"]
    cite = body["citations"][0]
    assert cite["filename"] == "guide.pdf" and cite["page"] == 1


def test_cross_document_question(env):
    http, svc, kb_id, state = env
    pdf = make_pdf([["1 HARDWARE", "Procedure MP-101 applies to the TX-440 traction inverter."]])
    docx = make_docx([("h1", "Depots"), ("p", "The TX-440 is serviced at Leeds Depot.")])
    doc_a = _upload(http, kb_id, "hardware.pdf", pdf, "application/pdf").json()["document"]["id"]
    doc_b = _upload(http, kb_id, "depots.docx", docx).json()["document"]["id"]
    assert svc.run_pending() == 2

    state["llm"] = MockProvider(
        script=["ANSWER: Procedure MP-101 applies to the TX-440. The TX-440 is serviced at Leeds Depot."]
    )
    res = _ask(http, kb_id, "Which procedure applies to the TX-440 and where is it serviced?")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["multi_document"] is True
    assert {c["document_id"] for c in body["citations"]} == {doc_a, doc_b}


def test_multi_hop_question(env):
    http, svc, kb_id, state = env
    hop1 = b"# Network\n\nThe Azure Line serves Harbour Row Station.\n"
    hop2 = b"# Incidents\n\nService incident 2026/01 affected Harbour Row Station.\n"
    d1 = _upload(http, kb_id, "network.md", hop1, "text/markdown").json()["document"]["id"]
    d2 = _upload(http, kb_id, "incidents.md", hop2, "text/markdown").json()["document"]["id"]
    assert svc.run_pending() == 2

    hits = _search(http, kb_id, "Which line serves the station affected by 2026/01?").json()
    assert {e["source"]["document_id"] for e in hits["evidence"]} >= {d1, d2}

    state["llm"] = MockProvider(
        script=[
            "ANSWER: Service incident 2026/01 affected Harbour Row Station. The Azure Line serves Harbour Row Station."
        ]
    )
    res = _ask(http, kb_id, "Which line serves the station affected by 2026/01?")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "answered", body
    assert {c["document_id"] for c in body["citations"]} == {d1, d2}


def test_no_evidence_abstains(env):
    http, svc, kb_id, state = env
    _upload(http, kb_id, "notes.md", b"# Notes\n\nThe TX-440 is an inverter.\n", "text/markdown")
    assert svc.run_pending() == 1

    state["llm"] = MockProvider(script=["ANSWER: INSUFFICIENT EVIDENCE"])
    res = _ask(http, kb_id, "What is the battery voltage of BX-999?")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "abstained" and body["reason"]


def test_conflicting_documents(env):
    http, svc, kb_id, state = env
    a = _upload(http, kb_id, "sheet-a.md", RATING_A, "text/markdown").json()["document"]["id"]
    b = _upload(http, kb_id, "sheet-b.md", RATING_B, "text/markdown").json()["document"]["id"]
    assert svc.run_pending() == 2

    state["llm"] = MockProvider(script=["ANSWER: The TX-440 has a rating of 400 kilowatts."])
    res = _ask(http, kb_id, "What is the rating of the TX-440 inverter?")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "conflict" and body["multi_document"] is True
    assert {c["document_id"] for c in body["citations"]} >= {a, b}


def test_delete_document_removes_it_from_retrieval(env):
    http, svc, kb_id, _ = env
    a = _upload(
        http, kb_id, "alpha.md", b"# Alpha\n\nProcedure MP-101 covers inverter TX-440.\n", "text/markdown"
    ).json()["document"]["id"]
    b = _upload(http, kb_id, "beta.md", b"# Beta\n\nProcedure MP-205 covers relay SG-12.\n", "text/markdown").json()[
        "document"
    ]["id"]
    assert svc.run_pending() == 2

    before = _search(http, kb_id, "MP-101 TX-440").json()["evidence"]
    assert any(e["source"]["document_id"] == a for e in before)

    deleted = http.delete(f"/v1/documents/{a}", headers=bearer(BOOT))
    assert deleted.status_code == 200 and deleted.json()["chunks_removed"] > 0
    assert http.get(f"/v1/documents/{a}", headers=bearer(BOOT)).status_code == 404

    after = _search(http, kb_id, "MP-101 TX-440").json()["evidence"]
    assert all(e["source"]["document_id"] != a for e in after)
    kept = _search(http, kb_id, "MP-205 SG-12").json()["evidence"]
    assert any(e["source"]["document_id"] == b for e in kept)


def test_updated_document_version_replaces_after_completion(env):
    http, svc, kb_id, state = env
    other_kb = http.post("/v1/knowledge-bases", json={"name": "other"}, headers=bearer(BOOT)).json()["id"]
    v1_bytes = b"# Policy\n\nThe TX-440 rating is 400 kilowatts. Maintenance interval is 6 months.\n"
    v2_bytes = b"# Policy\n\nThe TX-440 rating is 450 kilowatts. Maintenance interval is 12 months.\n"
    v3_bytes = b"# Policy\n\nThe TX-440 rating is 500 kilowatts. Maintenance interval is 18 months.\n"

    v1 = _upload(http, kb_id, "policy.md", v1_bytes, "text/markdown").json()["document"]
    assert v1["version"] == 1 and v1["replaces"] is None
    assert svc.run_pending() == 1

    # cross-KB replacement refused
    assert _upload(http, other_kb, "policy.md", v2_bytes, "text/markdown", replaces=v1["id"]).status_code == 409

    # non-editor / outsider cannot upload a replacement
    outsider = make_key(http, "outsider")["key"]
    ws = http.post("/v1/workspaces", json={"name": "Other"}, headers=bearer(outsider)).json()["id"]
    assert ws
    viewer_user = http.post(
        "/v1/admin/users",
        json={"name": "V", "email": "v@example.com", "password": "a very good password", "role": "user"},
        headers=bearer(BOOT),
    ).json()
    assert (
        http.put(
            "/v1/workspaces/ws_shared/members",
            json={"user_id": viewer_user["id"], "role": "viewer"},
            headers=bearer(BOOT),
        ).status_code
        == 200
    )
    token = http.post("/v1/auth/login", json={"email": "v@example.com", "password": "a very good password"}).json()[
        "token"
    ]
    assert (
        _upload(
            http, kb_id, "policy.md", v2_bytes, "text/markdown", headers=bearer(token), replaces=v1["id"]
        ).status_code
        == 403
    )

    # malformed v2 fails and leaves v1 intact
    bad = _upload(http, kb_id, "policy.pdf", make_pdf([[], []]), "application/pdf", replaces=v1["id"])
    assert bad.status_code == 202 and bad.json()["document"]["version"] == 2
    assert svc.run_pending() == 1
    assert http.get(f"/v1/documents/{bad.json()['document']['id']}", headers=bearer(BOOT)).json()["status"] == "failed"
    assert http.get(f"/v1/documents/{v1['id']}", headers=bearer(BOOT)).json()["status"] == "completed"
    assert any(e["source"]["document_id"] == v1["id"] for e in _search(http, kb_id, "TX-440 rating").json()["evidence"])

    # valid v2 queued: while pending, v1 keeps answering and a concurrent v2 is rejected
    up2 = _upload(http, kb_id, "policy-v2.md", v2_bytes, "text/markdown", replaces=v1["id"])
    assert up2.status_code == 202
    v2 = up2.json()["document"]
    assert v2["version"] == 2 and v2["replaces"] == v1["id"]
    assert _upload(http, kb_id, "policy-v2b.md", v3_bytes, "text/markdown", replaces=v1["id"]).status_code == 409
    assert any(e["source"]["document_id"] == v1["id"] for e in _search(http, kb_id, "400 kilowatts").json()["evidence"])

    # once v2 completes, v1 is gone and only v2 is retrieved
    assert svc.run_pending() == 1
    assert http.get(f"/v1/documents/{v1['id']}", headers=bearer(BOOT)).status_code == 404
    events = http.get(f"/v1/documents/{v2['id']}/history", headers=bearer(BOOT)).json()["events"]
    assert any(ev["event"] == "superseded" and ev["detail"] == v1["id"] for ev in events)
    hits = _search(http, kb_id, "TX-440 rating").json()["evidence"]
    assert hits and all(e["source"]["document_id"] == v2["id"] for e in hits)
    assert all("400 kilowatts" not in e["text"] for e in hits)
    assert any("450 kilowatts" in e["text"] for e in hits)

    state["llm"] = MockProvider(script=["ANSWER: The TX-440 rating is 450 kilowatts."])
    ans = _ask(http, kb_id, "What is the TX-440 rating?").json()
    assert "450" in ans["answer"] and {c["document_id"] for c in ans["citations"]} == {v2["id"]}

    # chaining v2 -> v3 increments version to 3 and deletes v2
    up3 = _upload(http, kb_id, "policy-v3.md", v3_bytes, "text/markdown", replaces=v2["id"])
    assert up3.status_code == 202 and up3.json()["document"]["version"] == 3
    assert svc.run_pending() == 1
    assert http.get(f"/v1/documents/{v2['id']}", headers=bearer(BOOT)).status_code == 404
    assert any("500 kilowatts" in e["text"] for e in _search(http, kb_id, "TX-440 rating").json()["evidence"])


def test_long_document_preserves_late_page_provenance(env):
    http, svc, kb_id, _ = env
    pages = [
        [f"{i} SECTION {i}", f"Standard inspection item {i} applies to depot unit DU-{i:03d}. " * 12]
        for i in range(1, 25)
    ]
    pages.append(["25 SPECIAL", "Unique calibration token ZQ-9918 applies to the final page sensor."])
    pdf = make_pdf(pages, title="Long manual")

    up = _upload(http, kb_id, "long-manual.pdf", pdf, "application/pdf")
    assert up.status_code == 202
    doc_id = up.json()["document"]["id"]
    assert svc.run_pending() == 1

    doc = http.get(f"/v1/documents/{doc_id}", headers=bearer(BOOT)).json()
    assert doc["status"] == "completed" and doc["page_count"] == 25 and doc["chunk_count"] >= 25
    hits = _search(http, kb_id, "ZQ-9918").json()["evidence"]
    assert hits and hits[0]["source"]["page"] == 25


def test_malformed_files_are_refused_or_fail_cleanly(env):
    http, svc, kb_id, _ = env
    # wrong extension / disguised executable refused synchronously
    bad_ext = _upload(http, kb_id, "notes.exe", b"MZ\x90\x00")
    assert bad_ext.status_code == 415
    disguised = _upload(http, kb_id, "fake.pdf", b"not really a pdf at all", "application/pdf")
    assert disguised.status_code == 415

    # truncated PDF passes header sniff, then fails during ingestion with no leftover chunks
    truncated = _upload(http, kb_id, "broken.pdf", b"%PDF-1.4\n1 0 obj\n<< /broken", "application/pdf")
    assert truncated.status_code == 202
    doc_id = truncated.json()["document"]["id"]
    assert svc.run_pending() == 1
    doc = http.get(f"/v1/documents/{doc_id}", headers=bearer(BOOT)).json()
    assert doc["status"] == "failed" and doc["chunk_count"] == 0 and doc["error"]
    assert svc.vectors.count(kb_id) == 0


def test_concurrent_uploads_and_questions(env):
    http, svc, kb_id, state = env
    seed = _upload(http, kb_id, "seed.md", b"# Seed\n\nTX-440 inverter lives in Leeds Depot.\n", "text/markdown")
    assert seed.status_code == 202
    assert svc.run_pending() == 1
    state["llm"] = MockProvider(script=["ANSWER: TX-440 inverter lives in Leeds Depot."])

    def upload_one(i):
        return _upload(
            http,
            kb_id,
            f"batch-{i}.md",
            f"# Batch {i}\n\nUnit UB-{i:03d} is assigned to Bay {i}.\n".encode(),
            "text/markdown",
        ).status_code

    def ask_one(i):
        return _ask(http, kb_id, f"Where is the TX-440 inverter? ({i})").status_code

    with ThreadPoolExecutor(max_workers=6) as pool:
        up_futures = [pool.submit(upload_one, i) for i in range(6)]
        ask_futures = [pool.submit(ask_one, i) for i in range(6)]
        up_codes = [f.result() for f in up_futures]
        ask_codes = [f.result() for f in ask_futures]

    assert up_codes == [202] * 6
    assert ask_codes == [200] * 6
    assert svc.run_pending() == 6
    docs = http.get(f"/v1/knowledge-bases/{kb_id}/documents", headers=bearer(BOOT)).json()
    assert docs["total"] == 7 and all(d["status"] == "completed" for d in docs["documents"])


def test_provider_outage_and_fallback(env):
    http, svc, kb_id, state = env
    _upload(http, kb_id, "a.md", b"# A\n\nMP-101 applies to the TX-440 traction inverter.\n", "text/markdown")
    assert svc.run_pending() == 1

    # outage without fallback returns 503 with structured error
    state["llm"] = _DownProvider(providers.ProviderUnavailable("upstream down", "groq", 503))
    res = _ask(http, kb_id, "Which procedure applies to TX-440?")
    assert res.status_code == 503 and res.json()["error"]["request_id"]

    # outage with healthy fallback still answers
    state["llm"] = FallbackProvider(
        [
            _DownProvider(providers.ProviderUnavailable("upstream down", "groq", 503)),
            MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."]),
        ]
    )
    ok = _ask(http, kb_id, "Which procedure applies to TX-440?")
    assert ok.status_code == 200 and ok.json()["status"] == "answered"
