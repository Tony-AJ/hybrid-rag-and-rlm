"""Stage 10 step 6: answer traces (store, API, flags) and structured answer logs."""

import dataclasses
import logging

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.llm import providers
from app.llm.providers import MockProvider
from tests.test_answers import PROCEDURE_Q, Failing
from tests.test_checks_kb import kb  # noqa: F401  (fixture)


def row(i, **extra):
    return {
        "id": f"t{i}",
        "kb_id": "kb1",
        "question": f"q{i}",
        "status": "answered",
        "created_at": f"2026-12-05T00:00:0{i}.000+00:00",
        "record": {"events": [{"event": "request"}], "n": i},
        **extra,
    }


def test_trace_repo_save_get_list_prune(kb):  # noqa: F811
    svc = kb[0]
    repo = svc.repos.traces
    for i in range(4):
        repo.save(row(i, status="abstained" if i == 3 else "answered"), max_rows=10)
    got = repo.get("t1")
    assert got["record"] == {"events": [{"event": "request"}], "n": 1} and got["input_tokens"] == 0
    listed = repo.list()
    assert listed["total"] == 4 and [r["id"] for r in listed["items"]] == ["t3", "t2", "t1", "t0"]
    assert "record" not in listed["items"][0]
    assert [r["id"] for r in repo.list(status="abstained")["items"]] == ["t3"]
    assert repo.list(kb_id="other")["total"] == 0
    assert [r["id"] for r in repo.list(limit=2, offset=1)["items"]] == ["t2", "t1"]
    repo.save(row(5), max_rows=2)
    assert repo.list()["total"] == 2 and repo.get("t0") is None and repo.get("t5") is not None
    repo.save(row(5, status="conflict"), max_rows=2)  # same id replaces
    assert repo.get("t5")["status"] == "conflict" and repo.get("missing") is None


@pytest.fixture
def client(kb, monkeypatch):  # noqa: F811
    from app import dependencies
    from app.main import app
    from app.routers import answers as answers_router

    svc, kb_id, docs = kb
    state = {
        "provider": MockProvider(script=["ANSWER: MP-101 applies to the TX-440 traction inverter."]),
        "settings": dataclasses.replace(get_settings(), trace_store=True, enable_debug_routes=True),
    }
    monkeypatch.setattr(answers_router, "get_settings", lambda: state["settings"])
    monkeypatch.setattr(dependencies, "get_settings", lambda: state["settings"])
    app.dependency_overrides[dependencies.get_ingestion] = lambda: svc
    app.dependency_overrides[dependencies.get_llm] = lambda: state["provider"]
    yield TestClient(app), kb_id, svc, state
    app.dependency_overrides.pop(dependencies.get_ingestion, None)
    app.dependency_overrides.pop(dependencies.get_llm, None)


def test_answer_trace_is_stored_and_readable(client):
    http, kb_id, _, _ = client
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id}, headers={"X-Request-ID": "req-abc"})
    assert res.status_code == 200 and res.json()["trace_stored"] is True
    answer = res.json()
    trace = http.get(f"/traces/{answer['answer_id']}").json()
    assert trace["status"] == "answered" and trace["provider"] == "mock" and trace["request_id"] == "req-abc"
    record = trace["record"]
    assert record["request"]["question"] == PROCEDURE_Q and record["request"]["kb_id"] == kb_id
    events = [e["event"] for e in record["events"]]
    assert events[0] == "request" and events[-1] == "done"
    assert {"generation", "evidence", "checks", "citations"} <= set(events)
    assert record["prompts"] and record["steps"]
    assert {e["chunk_id"] for e in record["evidence"]} >= {c["chunk_id"] for c in answer["citations"]}
    assert record["response"]["answer"] == answer["answer"] and record["response"]["checks"]["gate"]
    listed = http.get("/traces", params={"kb_id": kb_id, "status": "answered"}).json()
    assert listed["total"] == 1 and listed["items"][0]["id"] == answer["answer_id"]
    assert http.get("/traces", params={"status": "nonsense"}).status_code == 422
    assert http.get("/traces/nope").status_code == 404


def test_failed_answer_is_traced(client):
    http, kb_id, svc, state = client
    state["provider"] = Failing(providers.ProviderTimeout("slow", "groq"))
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id})
    assert res.status_code == 504
    items = http.get("/traces", params={"status": "error"}).json()["items"]
    assert len(items) == 1 and items[0]["error"] == "timeout" and items[0]["provider"] == "groq"
    record = svc.repos.traces.get(items[0]["id"])["record"]
    assert record["response"] is None and record["events"][-1]["event"] == "failed"


def test_trace_store_flag_and_store_failure(client, monkeypatch):
    http, kb_id, svc, state = client
    state["settings"] = dataclasses.replace(state["settings"], trace_store=False)
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id})
    assert res.status_code == 200 and res.json()["trace_stored"] is False
    assert http.get("/traces").json()["total"] == 0

    state["settings"] = dataclasses.replace(state["settings"], trace_store=True)

    def broken(*_a, **_k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(svc.repos.traces, "save", broken)
    res = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id})
    assert res.status_code == 200 and res.json()["trace_stored"] is False and res.json()["status"] == "answered"


def test_traces_are_developer_only(client):
    http, _, _, state = client
    state["settings"] = dataclasses.replace(state["settings"], enable_debug_routes=False)
    assert http.get("/traces").status_code == 404
    assert http.get("/traces/anything").status_code == 404


def test_answer_logs_are_structured_and_omit_text(client, caplog):
    http, kb_id, _, _ = client
    with caplog.at_level(logging.INFO, logger="app.answers"):
        answer = http.post("/answers", json={"question": PROCEDURE_Q, "kb_id": kb_id}).json()
    records = [r for r in caplog.records if r.name == "app.answers"]
    assert records and all(r.answer_id == answer["answer_id"] for r in records)
    messages = [r.getMessage() for r in records]
    assert "answer request" in messages and "answer done" in messages
    done = next(r for r in records if r.getMessage() == "answer done")
    assert done.f_status == "answered" and done.f_abstained is False
    checks = next(r for r in records if r.getMessage() == "answer checks")
    assert checks.f_status == "answered"
    for r in records:
        assert PROCEDURE_Q not in str(vars(r))  # questions and prompts stay out of logs


def test_trace_and_loop_settings_validation():
    from app.config import SettingsError, load_settings

    for env in ({"TRACE_MAX_ROWS": "-1"}, {"RLM_MAX_STEPS": "11"}, {"RLM_MAX_RETRIEVALS": "0"}, {"TRACE_STORE": "x"}):
        with pytest.raises(SettingsError):
            load_settings(env)
    settings = load_settings({"TRACE_STORE": "false", "TRACE_MAX_ROWS": "0"})
    assert settings.trace_store is False and settings.trace_max_rows == 0
