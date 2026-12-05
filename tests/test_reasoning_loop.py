"""Stage 10 step 2: the bounded loop's limits, failure handling and retrievers."""

import pytest

from app.llm.providers import MockProvider, ProviderTimeout
from app.reasoning.loop import ABSTAIN, Limits, format_evidence, normalise_query, run_loop
from app.reasoning.retrievers import KBRetriever
from tests.test_retrieval import kb  # noqa: F401  (fixture)

CHUNKS = {
    "a": {"node_id": "a", "text": "Alder Vale has 3 platforms.", "relations": {"served_by": ["line_azure"]}},
    "b": {"node_id": "b", "text": "The Azure Line runs every 10 minutes.", "relations": {}},
    "line_azure": {"node_id": "line_azure", "text": "The Azure Line serves Alder Vale.", "relations": {}},
}


class FakeRetriever:
    def __init__(self, by_query=None, fail=False):
        self.by_query = by_query or {}
        self.queries = []
        self.fail = fail

    def retrieve(self, query, top_k):
        if self.fail:
            raise RuntimeError("store down")
        self.queries.append(query)
        ids = self.by_query.get(query, ["a"])
        return [dict(CHUNKS[i], hop=0, retrieved_by_vector=True) for i in ids][:top_k]

    def fetch(self, target, exclude=()):
        return dict(CHUNKS[target], hop=None, retrieved_by_vector=False) if target in CHUNKS else None


def run(script, retriever=None, **limits):
    provider = MockProvider(script=script)
    events = []
    out = run_loop(
        retriever or FakeRetriever(),
        provider,
        "How many platforms at Alder Vale?",
        Limits(**limits),
        log=lambda event, **f: events.append(event),
    )
    return out, provider, events


def test_clean_stop_with_an_answer():
    out, provider, events = run(["ANSWER: Alder Vale has 3 platforms."], grounding="off")
    assert out.answer == "Alder Vale has 3 platforms." and out.stop_reason == "model_stopped"
    assert out.generation_calls == 1 and out.retrieval_calls == 1 and not out.abstained
    assert out.steps[0]["action"] == "answer" and "loop_done" in events and "search" in events


def test_search_then_answer():
    retriever = FakeRetriever({"azure line": ["b"]})
    out, _, _ = run(["SEARCH: azure line", "ANSWER: 3 platforms."], retriever, grounding="off")
    assert retriever.queries == ["How many platforms at Alder Vale?", "azure line"]
    assert out.evidence_ids == ["a", "b"] and out.steps[1]["new_evidence"] == ["b"]


def test_repeated_search_is_blocked():
    retriever = FakeRetriever()
    out, provider, events = run(["SEARCH: Azure  line!", "SEARCH: azure line", "3 platforms"], retriever)
    assert retriever.queries == ["How many platforms at Alder Vale?", "Azure  line!"]
    assert out.stop_reason == "repeated_search" and "search_blocked" in events
    assert out.stage_costs["answer"]["calls"] == 1 and out.answer == "3 platforms"


def test_empty_search_query_falls_back_to_the_question_and_is_blocked():
    out, _, _ = run(["SEARCH:", "3 platforms"])
    assert out.stop_reason == "repeated_search" and out.retrieval_calls == 1


def test_step_and_retrieval_budgets():
    retriever = FakeRetriever()
    out, provider, _ = run(["SEARCH: one", "final"], retriever, max_steps=2)
    assert out.stop_reason == "step_budget_exhausted" and out.retrieval_calls == 2
    assert out.steps[-1]["decision"] == "bounds_reached" and out.answer == "final"
    out, _, _ = run(["SEARCH: one", "final"], FakeRetriever(), max_retrievals=1)
    assert out.stop_reason == "retrieval_budget_exhausted" and out.retrieval_calls == 1


def test_token_budgets_stop_safely():
    out, provider, _ = run(["ANSWER: x"], max_input_tokens=10)
    assert provider.calls == 0 and out.abstained and out.abstain_reason == "input_token_budget_exhausted"
    assert out.answer == ABSTAIN
    out, provider, _ = run(["SEARCH: more", "ANSWER: x"], max_output_tokens=1)
    assert provider.calls == 1 and out.abstain_reason == "output_token_budget_exhausted"


def test_malformed_output():
    out, provider, _ = run(["", "Alder Vale has 3 platforms."], grounding="off")
    assert out.steps[0]["action"] == "malformed_empty" and provider.calls == 2 and not out.abstained
    out, _, _ = run(["ANSWER:", "   "])
    assert out.abstained and out.abstain_reason == "empty_model_output"
    out, _, _ = run(["It has three platforms."], grounding="off")
    assert out.steps[0]["action"] == "free_text_answer" and out.answer == "It has three platforms."


def test_abstention_reasons():
    out, _, _ = run(["ANSWER: INSUFFICIENT EVIDENCE"])
    assert out.abstained and out.abstain_reason == "model_abstained"
    empty = FakeRetriever({"How many platforms at Alder Vale?": []})
    out, _, _ = run(["INSUFFICIENT EVIDENCE"], empty)
    assert out.abstain_reason == "no_evidence"


def test_grounding_fetches_cited_links():
    out, provider, _ = run(["ANSWER: line_azure serves it.", "The Azure Line serves Alder Vale (3 platforms)."])
    ground = next(s for s in out.steps if s["step"] == "grounding")
    assert ground["mode"] == "lean" and ground["cited_from_links"] == ["line_azure"] and ground["answer_changed"]
    assert out.evidence_ids == ["a", "line_azure"] and "Draft answer: line_azure serves it." in provider.prompts[-1]

    class NoFetch(FakeRetriever):
        def fetch(self, target, exclude=()):
            return None

    out, provider, events = run(["ANSWER: line_azure serves it."], NoFetch())
    assert {"step": "grounding_fetch", "failed": ["line_azure"]} in out.steps and "fetch_failed" in events
    assert provider.calls == 1
    out, _, _ = run(["ANSWER: line_azure serves it."], grounding="off")
    assert out.steps[-1] == {"step": "grounding", "mode": "off", "cited_from_links_unverified": ["line_azure"]}


def test_errors_propagate():
    with pytest.raises(RuntimeError, match="store down"):
        run(["x"], FakeRetriever(fail=True))

    class Down:
        def generate(self, prompt):
            raise ProviderTimeout("slow", "groq")

    with pytest.raises(ProviderTimeout):
        run_loop(FakeRetriever(), Down(), "q", Limits())


def test_evidence_cap_and_limits_validation():
    retriever = FakeRetriever({"How many platforms at Alder Vale?": ["a", "b"]})
    out, _, _ = run(["ANSWER: x"], retriever, max_evidence_chunks=1, grounding="off")
    assert out.evidence_ids == ["a"]
    for bad in ({"grounding": "x"}, {"max_steps": 0}, {"max_input_tokens": 0}, {"max_grounding_chunks": -1}):
        with pytest.raises(ValueError):
            Limits(**bad)
    assert normalise_query("  Azure, LINE? ") == "azure line"
    assert "Links: served_by -> line_azure" in format_evidence([CHUNKS["a"]])


def test_kb_retriever_end_to_end(kb):  # noqa: F811
    svc, kb_id, docs = kb
    retriever = KBRetriever(svc, kb_id, seed_k=1)
    chunks = retriever.retrieve("Which station does the North Signal Depot serve?", 5)
    first = chunks[0]
    assert first["relations"] == {"North Signal Depot serves": ["Harbour Row Station"]}
    assert first["source"]["filename"] == "network.md"
    fetched = retriever.fetch("Harbour Row Station", exclude=[first["node_id"]])
    assert fetched and "twelve platforms" in fetched["text"]
    assert retriever.fetch("Nowhere Station") is None

    provider = MockProvider(script=["ANSWER: Harbour Row Station.", "Harbour Row Station, which has twelve platforms."])
    out = run_loop(retriever, provider, "Which station does the North Signal Depot serve?", Limits(top_k=1))
    assert out.answer.startswith("Harbour Row Station") and not out.abstained
    assert any("twelve platforms" in c["text"] for c in out.evidence)
