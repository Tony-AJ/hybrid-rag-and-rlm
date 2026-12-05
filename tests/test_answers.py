"""Stage 10 steps 3-4: answers with citations, facts vs uncertainty, multi-document, the API."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.llm import providers
from app.llm.providers import MockProvider
from app.reasoning import answers
from app.reasoning.checks import pipeline
from tests.test_checks_kb import kb  # noqa: F401  (fixture)

SETTINGS = SimpleNamespace(rlm_max_steps=3, rlm_max_retrievals=3, verifier_enabled=True, relation_verify=True)
PROCEDURE_Q = "Which procedure applies to the TX-440 traction inverter?"
RATING_Q = "What is the rating of the TX-440 inverter?"


def ask(svc, kb_id, script, question=PROCEDURE_Q, **overrides):
    provider = MockProvider(script=script)
    trace = answers.Trace("t1")
    request = answers.request_from_settings(SETTINGS, question=question, kb_id=kb_id, **overrides)
    return answers.answer(svc, provider, request, trace), provider, trace


def test_split_sentences():
    assert answers.split_sentences("A is 1. B is 2.\n- C is 3\n2) D; E") == ["A is 1.", "B is 2.", "C is 3", "D;", "E"]
    assert answers.split_sentences("  ") == []
    assert answers.split_sentences("Version 2.5 of MP-101 applies.") == ["Version 2.5 of MP-101 applies."]


def test_strip_markers():
    assert answers.strip_markers("A is 9 minutes 【1】. B is 2 [2, 3].") == "A is 9 minutes. B is 2."
    assert answers.strip_markers("See 【4†source】 and [1].") == "See and."
    assert answers.strip_markers("Platform 2 [a] stays; MP-101 (1) too.") == "Platform 2 [a] stays; MP-101 (1) too."
    assert answers.strip_markers("") == ""


def test_evidence_markers_do_not_make_a_fact_uncertain(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, _, trace = ask(svc, kb_id, ["ANSWER: MP-101 applies to the TX-440 traction inverter 【1】."])
    assert out["answer"] == "MP-101 applies to the TX-440 traction inverter."
    assert [f["text"] for f in out["facts"]] == [out["answer"]] and out["uncertain"] == []
    assert "markers_removed" in [e["event"] for e in trace.events]


def test_supported_answer_has_cited_facts(kb):  # noqa: F811
    svc, kb_id, docs = kb
    out, provider, trace = ask(svc, kb_id, ["ANSWER: MP-101 applies to the TX-440 traction inverter."])
    assert out["status"] == "answered" and not out["abstained"]
    assert out["answer"] == "MP-101 applies to the TX-440 traction inverter."
    assert len(out["facts"]) == 1 and out["uncertain"] == []
    cite = out["citations"][out["facts"][0]["citations"][0] - 1]
    assert cite["document_id"] == docs["maint.md"] and cite["filename"] == "maint.md"
    assert cite["section"] and "MP-101" in cite["quote"] and "TX-440" in cite["quote"]
    assert out["documents"] == [
        {"document_id": docs["maint.md"], "filename": "maint.md", "title": cite["title"], "citations": [1]}
    ]
    assert out["multi_document"] is False
    assert out["checks"]["applied"] and out["checks"]["relver"]["decision"] == "keep"
    assert out["usage"]["generation_calls"] == provider.calls >= 1
    events = [e["event"] for e in trace.events]
    assert events[0] == "request" and events[-1] == "done"
    assert events.index("evidence") < events.index("checks") < events.index("citations")
    assert "generation" in events and trace.run is not None and trace.run.prompts


def test_conflicting_documents_give_a_multi_document_answer(kb):  # noqa: F811
    svc, kb_id, docs = kb
    out, _, _ = ask(svc, kb_id, ["ANSWER: The TX-440 has a rating of 400 kilowatts."], RATING_Q, top_k=8)
    assert out["status"] == "conflict" and out["multi_document"] is True
    assert {d["document_id"] for d in out["documents"]} == {docs["a.md"], docs["b.md"]}
    assert "400" in out["answer"] and "450" in out["answer"]
    assert out["loop"]["draft"] == "The TX-440 has a rating of 400 kilowatts."


def test_document_scope(kb):  # noqa: F811
    svc, kb_id, docs = kb
    out, _, _ = ask(
        svc,
        kb_id,
        ["ANSWER: The TX-440 has a rating of 400 kilowatts."],
        RATING_Q,
        document_ids=[docs["a.md"], "doc-missing"],
    )
    assert out["status"] == "answered" and out["multi_document"] is False
    assert [d["document_id"] for d in out["documents"]] == [docs["a.md"]]
    assert any("doc-missing" in w for w in out["warnings"])


def test_unsupported_relation_abstains_without_citations(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, _, trace = ask(svc, kb_id, ["ANSWER: MP-205 applies to the TX-440."])
    assert out["status"] == "abstained" and out["answer"] == pipeline.ABSTAIN
    assert out["facts"] == [] and out["citations"] == [] and "not stated" in out["reason"]
    assert out["loop"]["draft"] == "MP-205 applies to the TX-440."
    assert next(e for e in trace.events if e["event"] == "checks")["status"] == "abstained"


def test_uncited_sentence_is_uncertain(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, _, _ = ask(
        svc,
        kb_id,
        ["ANSWER: MP-101 applies to the TX-440 traction inverter. It was revised in 1999."],
        verify=False,
    )
    assert out["checks"]["applied"] is False and out["status"] == "answered"
    assert [f["text"] for f in out["facts"]] == ["MP-101 applies to the TX-440 traction inverter."]
    assert out["uncertain"] == [
        {"text": "It was revised in 1999.", "citations": [], "why": "no evidence chunk states 1999"}
    ]


def test_answer_with_nothing_supported_warns(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, _, _ = ask(svc, kb_id, ["ANSWER: Purple elephants dance quietly."], verify=False)
    assert out["facts"] == [] and len(out["uncertain"]) == 1
    assert any("no sentence of the answer" in w for w in out["warnings"])


def test_model_abstention_and_relation_flag(kb):  # noqa: F811
    svc, kb_id, _ = kb
    out, _, _ = ask(svc, kb_id, ["ANSWER: INSUFFICIENT EVIDENCE"])
    assert out["status"] == "abstained" and out["reason"] == "model_abstained" and out["checks"]["applied"] is False
    out, _, _ = ask(svc, kb_id, ["ANSWER: MP-205 applies to the TX-440."], relation_verify=False)
    assert out["status"] == "answered" and "relver" not in out["checks"]


def test_empty_knowledge_base_does_not_call_the_model(kb):  # noqa: F811
    svc, _, _ = kb
    empty = svc.create_kb("empty", "")
    out, provider, _ = ask(svc, empty["id"], ["ANSWER: x"])
    assert out["status"] == "abstained" and provider.calls == 0
    assert out["loop"]["stop_reason"] == "empty_scope" and "no completed documents" in out["reason"]
    svc_kb = kb[1]
    out, provider, _ = ask(svc, svc_kb, ["ANSWER: x"], document_ids=["nope"])
    assert provider.calls == 0 and "requested scope" in out["reason"]


def test_request_validation(kb):  # noqa: F811
    svc, kb_id, _ = kb
    for bad in ({"question": "   "}, {"question": "x" * 2001}, {"question": "q", "min_confidence": 2}):
        with pytest.raises(ValueError):
            answers.AnswerRequest(kb_id=kb_id, **bad)
    with pytest.raises(LookupError):
        ask(svc, "kb-missing", ["ANSWER: x"])
    req = answers.request_from_settings(
        SimpleNamespace(rlm_max_steps=2, rlm_max_retrievals=1, verifier_enabled=False, relation_verify=False),
        question="q",
        kb_id=kb_id,
        verify=None,
    )
    assert (req.max_steps, req.max_retrievals, req.verify, req.relation_verify) == (2, 1, False, False)


# ------------------------------------------------------------------------ API


class Failing:
    name, model = "groq", "m"

    def __init__(self, exc):
        self.exc = exc

    def describe(self):
        return {"provider": "groq", "model": "m"}

    def generate(self, prompt):
        raise self.exc


@pytest.fixture
def client(kb):  # noqa: F811
    from app import dependencies
    from app.main import app

    svc, kb_id, docs = kb
    state = {"provider": MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."])}
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: state["provider"]
    yield TestClient(app), kb_id, docs, state
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def test_api_answer(client):
    http, kb_id, docs, _ = client
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id})
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["status"] == "answered" and body["facts"] and body["citations"][0]["document_id"] == docs["maint.md"]
    assert body["answer_id"] and body["model"]["provider"] == "mock" and "versions" in body


def test_api_validation_and_lookup_errors(client):
    http, kb_id, _, _ = client
    assert http.post("/answers", json={"question": "", "kb_id": kb_id}).status_code == 422
    assert http.post("/answers", json={"question": "   ", "kb_id": kb_id}).status_code == 422
    assert http.post("/answers", json={"question": "q", "kb_id": kb_id, "top_k": 0}).status_code == 422
    assert http.post("/answers", json={"question": "q", "kb_id": kb_id, "max_steps": 99}).status_code == 422
    res = http.post("/answers", json={"question": "q", "kb_id": "kb-missing"})
    assert res.status_code == 404 and "kb-missing" in res.json()["error"]["message"]
    res = http.post("/answers", json={"question": "q"})  # no KB named "default" in this fixture
    assert res.status_code == 404 and "default" in res.json()["error"]["message"]


@pytest.mark.parametrize(
    "exc, status, header",
    [
        (providers.RateLimited("slow down", "groq", retry_after_s=2.2), 429, "3"),
        (providers.RateLimited("slow down", "groq"), 429, None),
        (providers.QuotaExhausted("tokens per day", "groq", 429), 429, None),
        (providers.ProviderTimeout("timeout", "groq"), 504, None),
        (providers.ProviderUnavailable("down", "groq", 503), 503, None),
        (providers.TransientError("500", "groq", 500), 503, None),
        (providers.MalformedResponse("no choices", "groq"), 502, None),
        (providers.ContextTooLong("too long", "groq", 400), 413, None),
    ],
)
def test_api_provider_errors(client, exc, status, header):
    http, kb_id, _, state = client
    state["provider"] = Failing(exc)
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id})
    assert res.status_code == status, res.text
    assert res.headers.get("Retry-After") == header
    assert res.json()["error"]["request_id"]
