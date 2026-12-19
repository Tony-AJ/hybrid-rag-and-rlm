"""Stage 14 step 2: the end-to-end scenarios of the roadmap, through the /v1 HTTP API only.

Each test is one scenario a user meets: auth is on, files go through upload, the ingestion
queue runs, and questions go through /v1/answers or /v1/kb/{id}/ask. The model is scripted
(MockProvider) so the scenario checks the product's behaviour, not a model's luck; answer
quality with a real model is measured separately (Stage 14 step 4, docs/EVALUATION.md).

    1 one PDF, a factual question        7 a new version of a document
    2 a cross-document question          8 a long document
    3 a multi-hop question               9 a malformed file
    4 a question with no evidence       10 concurrent uploads and questions
    5 conflicting documents             11 provider outage (and fallback)
    6 delete a document, then it is gone from retrieval and answers
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from app import dependencies
from app.llm import providers
from app.llm.providers import FallbackProvider, MockProvider
from app.main import app
from tests.doc_fixtures import make_pdf
from tests.test_answers import Failing
from tests.test_auth import BOOT, api, bearer, make_key  # noqa: F401  (fixture)
from tests.test_checks_kb import kb  # noqa: F401  (fixture used by `api`)

MD = "text/markdown"


@pytest.fixture
def env(api):  # noqa: F811
    """A fresh knowledge base owned by an editor key, and a helper to swap the model."""
    http, svc, _, _ = api
    h = bearer(make_key(http, "analyst")["key"])
    kb_id = http.post("/v1/knowledge-bases", json={"name": "scenarios"}, headers=h).json()["id"]

    def model(provider):
        app.dependency_overrides[dependencies.get_llm] = lambda: provider

    def upload(name, data, media=MD, **form):
        res = http.post("/v1/documents", data={"kb_id": kb_id, **form}, files={"file": (name, data, media)}, headers=h)
        assert res.status_code in (200, 202), res.text
        return res.json()["document"]

    last = {}

    def ask(question, script=None, **body):
        if script is not None:
            last["provider"] = MockProvider(script=script)
            model(last["provider"])
        return http.post("/v1/answers", json={"question": question, "kb_id": kb_id, **body}, headers=h)

    def search(query):
        res = http.post("/v1/retrieval/search", json={"kb_id": kb_id, "query": query}, headers=h)
        assert res.status_code == 200, res.text
        return res.json()["evidence"]

    return {
        "http": http,
        "svc": svc,
        "h": h,
        "kb": kb_id,
        "upload": upload,
        "ask": ask,
        "search": search,
        "model": model,
        "model_calls": lambda: last["provider"].calls,
    }


def cited_documents(body):
    return {c["document_id"] for c in body["citations"]}


# 1 ------------------------------------------------------------------------------------------
def test_one_pdf_and_a_factual_question(env):
    pdf = make_pdf(
        [
            ["Depot Handbook", "Opening hours are listed per depot."],
            ["2. Kestrel Yard", "Kestrel Yard opens at 06:00 and closes at 22:00."],
        ],
        title="Depot Handbook",
    )
    doc = env["upload"]("handbook.pdf", pdf, "application/pdf")
    assert env["svc"].run_pending() == 1
    got = env["http"].get(f"/v1/documents/{doc['id']}", headers=env["h"]).json()
    assert got["status"] == "completed" and got["page_count"] == 2

    res = env["ask"]("When does Kestrel Yard open?", ["ANSWER: Kestrel Yard opens at 06:00."])
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "answered" and not body["abstained"]
    cite = body["citations"][body["facts"][0]["citations"][0] - 1]
    assert cite["document_id"] == doc["id"] and cite["filename"] == "handbook.pdf" and cite["page"] == 2
    assert "06:00" in cite["quote"]


# 2 ------------------------------------------------------------------------------------------
def test_a_cross_document_question(env):
    a = env["upload"]("staff.md", b"# Staff\n\nPriya Nair leads the Kestrel Yard maintenance team.\n")
    b = env["upload"]("sites.md", b"# Sites\n\nKestrel Yard is located in Alder Vale.\n")
    env["svc"].run_pending()
    res = env["ask"](
        "Who leads the team at Kestrel Yard, and where is Kestrel Yard?",
        ["ANSWER: Priya Nair leads the Kestrel Yard maintenance team. Kestrel Yard is located in Alder Vale."],
    )
    body = res.json()
    assert body["status"] == "answered", body
    assert len(body["facts"]) == 2 and body["uncertain"] == []
    assert cited_documents(body) == {a["id"], b["id"]} and body["multi_document"] is True


# 3 ------------------------------------------------------------------------------------------
def test_a_multi_hop_question(env):
    env["upload"]("procedures.md", b"# Procedures\n\nMaintenance procedure MP-101 applies to the TX-440 inverter.\n")
    env["upload"]("fleet.md", b"# Fleet\n\nThe TX-440 is installed at Harbour Row Station.\n")
    env["svc"].run_pending()
    script = [
        "SEARCH: where is the TX-440 inverter installed",
        "ANSWER: MP-101 applies to the TX-440 inverter. The TX-440 is installed at Harbour Row Station.",
    ]
    res = env["ask"]("At which station is the equipment covered by MP-101 installed?", script)
    body = res.json()
    assert body["status"] == "answered", body
    assert len(cited_documents(body)) == 2 and body["uncertain"] == []
    assert env["model_calls"]() == 2  # one SEARCH step, then the answer


# 4 ------------------------------------------------------------------------------------------
def test_a_question_with_no_evidence(env):
    env["upload"]("sites.md", b"# Sites\n\nKestrel Yard is located in Alder Vale.\n")
    env["svc"].run_pending()
    # the model admits it
    body = env["ask"]("What is the CEO's salary?", ["INSUFFICIENT EVIDENCE"]).json()
    assert body["status"] == "abstained" and body["abstained"] and body["citations"] == []
    # the model invents something: nothing in it is supported, so nothing is presented as fact
    body = env["ask"]("What is the CEO's salary?", ["ANSWER: The CEO earns 2 million dollars a year."]).json()
    assert body["facts"] == [] and body["uncertain"], body


# 5 ------------------------------------------------------------------------------------------
def test_conflicting_documents(env):
    a = env["upload"]("sheet-a.md", b"# Sheet A\n\nThe TX-440 inverter has a rating of 400 kilowatts.\n")
    b = env["upload"]("sheet-b.md", b"# Sheet B\n\nThe TX-440 inverter has a rating of 450 kilowatts.\n")
    env["svc"].run_pending()
    body = env["ask"]("What is the rating of the TX-440 inverter?", ["ANSWER: The rating is 400 kilowatts."]).json()
    assert body["status"] == "conflict" and body["multi_document"]
    assert {a["id"], b["id"]} <= {d["document_id"] for d in body["documents"]}


# 6 ------------------------------------------------------------------------------------------
def test_deleted_document_is_gone_from_retrieval_and_answers(env):
    keep = env["upload"]("sites.md", b"# Sites\n\nKestrel Yard is located in Alder Vale.\n")
    gone = env["upload"]("secret.md", b"# Project\n\nProject Halcyon has a budget of 9 million pounds.\n")
    env["svc"].run_pending()
    assert gone["id"] in {e["source"]["document_id"] for e in env["search"]("Project Halcyon budget")}

    out = env["http"].delete(f"/v1/documents/{gone['id']}", headers=env["h"]).json()
    assert out["chunks_removed"] >= 1 and out["vectors_removed"] >= 1
    assert env["http"].get(f"/v1/documents/{gone['id']}", headers=env["h"]).status_code == 404
    hits = env["search"]("Project Halcyon budget")
    assert gone["id"] not in {e["source"]["document_id"] for e in hits}
    assert all("Halcyon" not in e["text"] for e in hits)

    body = env["ask"]("What is the budget of Project Halcyon?", ["ANSWER: Project Halcyon has a budget of 9 million."])
    body = body.json()
    assert gone["id"] not in cited_documents(body) and body["facts"] == []
    assert keep["id"] not in cited_documents(body) or body["facts"] == []


# 7 ------------------------------------------------------------------------------------------
def test_new_version_replaces_the_old_one(env):
    v1 = env["upload"]("rates.md", b"# Rates\n\nThe TX-440 inverter has a rating of 400 kilowatts.\n")
    env["svc"].run_pending()
    v2 = env["upload"](
        "rates.md", b"# Rates\n\nThe TX-440 inverter has a rating of 450 kilowatts.\n", replaces=v1["id"]
    )
    assert v2["version"] == 2 and v2["replaces"] == v1["id"]
    # until v2 is ingested, v1 keeps answering
    assert v1["id"] in {e["source"]["document_id"] for e in env["search"]("TX-440 rating")}
    env["svc"].run_pending()

    assert env["http"].get(f"/v1/documents/{v1['id']}", headers=env["h"]).status_code == 404
    docs = env["http"].get(f"/v1/knowledge-bases/{env['kb']}/documents", headers=env["h"]).json()["documents"]
    assert [(d["id"], d["version"]) for d in docs] == [(v2["id"], 2)]
    hits = env["search"]("TX-440 rating")
    assert {e["source"]["document_id"] for e in hits} == {v2["id"]}
    body = env["ask"]("What is the rating of the TX-440 inverter?", ["ANSWER: The rating is 450 kilowatts."]).json()
    assert body["status"] == "answered" and cited_documents(body) == {v2["id"]}
    job = env["http"].get(f"/v1/documents/{v2['id']}", headers=env["h"]).json()["jobs"][-1]
    assert job["metrics"]["superseded"]["document_id"] == v1["id"]


def test_new_version_rules(env):
    v1 = env["upload"]("rates.md", b"# Rates\n\nRating 400.\n")
    env["svc"].run_pending()
    http, h = env["http"], env["h"]
    other = http.post("/v1/knowledge-bases", json={"name": "other"}, headers=h).json()["id"]
    files = {"file": ("rates.md", b"# Rates\n\nRating 450.\n", MD)}
    res = http.post("/v1/documents", data={"kb_id": other, "replaces": v1["id"]}, files=files, headers=h)
    assert res.status_code == 409 and "knowledge base" in res.json()["error"]["message"]
    res = http.post("/v1/documents", data={"replaces": "doc_missing"}, files=files, headers=h)
    assert res.status_code == 404
    env["upload"]("rates.md", b"# Rates\n\nRating 450.\n", replaces=v1["id"])
    res = http.post(
        "/v1/documents",
        data={"replaces": v1["id"]},
        files={"file": ("rates.md", b"# R\n\nRating 500.\n", MD)},
        headers=h,
    )
    assert res.status_code == 409 and "already being ingested" in res.json()["error"]["message"]


def test_failed_new_version_keeps_the_old_one(env):
    v1 = env["upload"]("rates.md", b"# Rates\n\nThe TX-440 inverter has a rating of 400 kilowatts.\n")
    env["svc"].run_pending()
    bad = env["upload"]("rates.md", b"\n\n   \n", replaces=v1["id"])  # parses to nothing
    env["svc"].run_pending()
    assert env["http"].get(f"/v1/documents/{bad['id']}", headers=env["h"]).json()["status"] == "failed"
    assert env["http"].get(f"/v1/documents/{v1['id']}", headers=env["h"]).json()["status"] == "completed"
    assert v1["id"] in {e["source"]["document_id"] for e in env["search"]("TX-440 rating")}


# 8 ------------------------------------------------------------------------------------------
def test_a_long_document(env):
    pages = [[f"Section {p}", f"Routine inspection note {p} for depot equipment."] for p in range(1, 80)]
    pages.append(["Section 80", "The emergency contact for Kestrel Yard is extension 4471."])
    doc = env["upload"]("long.pdf", make_pdf(pages), "application/pdf")
    assert env["svc"].run_pending() == 1
    got = env["http"].get(f"/v1/documents/{doc['id']}", headers=env["h"]).json()
    assert got["status"] == "completed" and got["page_count"] == 80 and got["chunk_count"] >= 10
    hits = env["search"]("emergency contact Kestrel Yard extension")
    assert hits[0]["source"]["page"] == 80 and "4471" in hits[0]["text"]
    body = env["ask"]("What is the emergency contact for Kestrel Yard?", ["ANSWER: Extension 4471."]).json()
    assert body["status"] == "answered" and body["citations"][0]["page"] == 80


# 9 ------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name, data, status",
    [
        ("fake.pdf", b"not a pdf at all", 415),
        ("fake.docx", b"plain text", 415),
        ("image.png", b"\x89PNG\r\n", 415),
        ("empty.md", b"", 400),
        ("binary.txt", b"abc\x00\x01\x02def", 415),
    ],
)
def test_malformed_file_is_refused_at_upload(env, name, data, status):
    res = env["http"].post(
        "/v1/documents",
        data={"kb_id": env["kb"]},
        files={"file": (name, data, "application/octet-stream")},
        headers=env["h"],
    )
    assert res.status_code == status, res.text
    assert env["http"].get(f"/v1/knowledge-bases/{env['kb']}/documents", headers=env["h"]).json()["total"] == 0


def test_malformed_file_that_passes_upload_fails_ingestion_cleanly(env):
    good = env["upload"]("sites.md", b"# Sites\n\nKestrel Yard is located in Alder Vale.\n")
    broken = env["upload"]("broken.pdf", make_pdf([["cut"]])[:150], "application/pdf")  # PDF header, truncated
    env["svc"].run_pending()
    got = env["http"].get(f"/v1/documents/{broken['id']}", headers=env["h"]).json()
    assert got["status"] == "failed" and "PDF" in got["error"] and got["chunk_count"] == 0
    assert env["http"].post(f"/v1/documents/{broken['id']}/retry", headers=env["h"]).status_code == 202
    env["svc"].run_pending()
    assert env["http"].get(f"/v1/documents/{broken['id']}", headers=env["h"]).json()["status"] == "failed"
    # the rest of the knowledge base still answers
    body = env["ask"]("Where is Kestrel Yard?", ["ANSWER: Kestrel Yard is located in Alder Vale."]).json()
    assert body["status"] == "answered" and cited_documents(body) == {good["id"]}


# 10 -----------------------------------------------------------------------------------------
def test_concurrent_uploads_and_questions(env):
    env["upload"]("seed.md", b"# Seed\n\nKestrel Yard is located in Alder Vale.\n")
    env["svc"].run_pending()
    env["model"](MockProvider())  # answers from the evidence; safe to share between threads
    http, h, kb_id = env["http"], env["h"], env["kb"]
    stop = threading.Event()
    worker_errors = []

    def worker():
        while not stop.is_set():
            try:
                if not env["svc"].run_next():
                    stop.wait(0.01)
            except Exception as exc:  # pragma: no cover - reported below
                worker_errors.append(exc)

    def upload(i):
        data = f"# Depot {i}\n\nDepot {i} has {i + 3} service bays.\n".encode()
        return http.post("/v1/documents", data={"kb_id": kb_id}, files={"file": (f"d{i}.md", data, MD)}, headers=h)

    def question(i):
        return http.post("/v1/answers", json={"question": "Where is Kestrel Yard?", "kb_id": kb_id}, headers=h)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(upload, i) for i in range(12)] + [pool.submit(question, i) for i in range(12)]
            results = [f.result() for f in futures]
        assert [r.status_code for r in results[:12]] == [202] * 12
        assert all(r.status_code == 200 and r.json()["status"] in ("answered", "abstained") for r in results[12:])
        for _ in range(500):  # let the worker finish the queue
            if env["svc"].repos.jobs.pending_count() == 0:
                break
            stop.wait(0.02)
    finally:
        stop.set()
        thread.join(5)
    env["svc"].run_pending()
    assert worker_errors == []
    docs = http.get(f"/v1/knowledge-bases/{kb_id}/documents", params={"limit": 50}, headers=h).json()
    assert docs["total"] == 13 and {d["status"] for d in docs["documents"]} == {"completed"}
    hits = env["search"]("Depot 7 service bays")
    assert any("Depot 7 has 10 service bays" in e["text"] for e in hits)


# 11 -----------------------------------------------------------------------------------------
def test_provider_outage(env):
    env["upload"]("sites.md", b"# Sites\n\nKestrel Yard is located in Alder Vale.\n")
    env["svc"].run_pending()
    env["model"](Failing(providers.ProviderUnavailable("connection refused", "groq", 503)))
    res = env["ask"]("Where is Kestrel Yard?")
    assert res.status_code == 503 and "groq" in res.json()["error"]["message"]
    # conversations report the same failure and keep no half answer
    http, h = env["http"], env["h"]
    res = http.post(f"/v1/kb/{env['kb']}/ask", json={"question": "Where is Kestrel Yard?"}, headers=h)
    assert res.status_code == 503
    assert http.get("/v1/history", headers=h).json()["total"] == 0
    # retrieval does not need the model and keeps working
    assert env["search"]("Kestrel Yard")
    # a fallback provider takes over
    env["model"](
        FallbackProvider(
            [
                Failing(providers.ProviderUnavailable("down", "groq", 503)),
                MockProvider(script=["ANSWER: Kestrel Yard is located in Alder Vale."]),
            ]
        )
    )
    body = env["ask"]("Where is Kestrel Yard?").json()
    assert body["status"] == "answered"
    # and when the provider is back, answers resume
    body = env["ask"]("Where is Kestrel Yard?", ["ANSWER: Kestrel Yard is located in Alder Vale."]).json()
    assert body["status"] == "answered"
