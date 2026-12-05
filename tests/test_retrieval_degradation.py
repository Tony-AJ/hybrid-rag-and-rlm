"""Unit tests for experiments.retrieval_degradation on a toy retriever. No stores, no model."""

import pytest

from experiments.retrieval_degradation import DegradedRetriever, normalise_query, spec_sha256

NODES = ["n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8"]
RELATIONS = {"n1": {"rel": ["n2"]}, "n2": {"rel": ["n3"]}}


class ToyRetriever:
    """Ranks NODES in order for any query; text and relations from fixed tables."""

    def __init__(self):
        self.queries = []

    def retrieve(self, query, top_k):
        self.queries.append((query, top_k))
        return [self._chunk(node) for node in NODES[:top_k]]

    def _chunk(self, node):
        return {
            "node_id": node,
            "text": f"text of {node}",
            "hop": 0,
            "retrieved_by_vector": True,
            "relations": RELATIONS.get(node, {}),
        }

    def fetch(self, node):
        return self._chunk(node) if node in NODES else None

    def relations(self, node):
        return RELATIONS.get(node, {})

    def as_record(self):
        return {"retriever": "toy"}


def ids(chunks):
    return [chunk["node_id"] for chunk in chunks]


def test_empty_spec_passes_through():
    base = ToyRetriever()
    wrapped = DegradedRetriever(base, {})
    assert ids(wrapped.retrieve("q", 3)) == ["n1", "n2", "n3"]
    assert base.queries == [("q", 3)]
    assert wrapped.fetch("n1") == base.fetch("n1")


def test_hide_all_scope_refills_from_overfetch():
    wrapped = DegradedRetriever(ToyRetriever(), {"hide": ["n1", "n3"], "hide_scope": "all"})
    assert ids(wrapped.retrieve("anything", 3)) == ["n2", "n4", "n5"]
    assert ids(wrapped.retrieve("other query", 3)) == ["n2", "n4", "n5"]


def test_hidden_node_still_fetchable_with_relations():
    wrapped = DegradedRetriever(ToyRetriever(), {"hide": ["n1"], "hide_scope": "all"})
    assert wrapped.fetch("n1")["text"] == "text of n1"
    assert wrapped.relations("n1") == {"rel": ["n2"]}


def test_question_scope_hides_only_the_question():
    spec = {"hide": ["n1"], "hide_scope": "question", "question": "Which stations sit beside X?"}
    wrapped = DegradedRetriever(ToyRetriever(), spec)
    assert "n1" not in ids(wrapped.retrieve("which  stations sit BESIDE x? ", 3))
    assert ids(wrapped.retrieve("stations next to X", 3)) == ["n1", "n2", "n3"]
    assert [call["hide_active"] for call in wrapped.calls] == [True, False]


def test_question_scope_requires_question():
    with pytest.raises(ValueError):
        DegradedRetriever(ToyRetriever(), {"hide": ["n1"], "hide_scope": "question"})
    with pytest.raises(ValueError):
        DegradedRetriever(ToyRetriever(), {"hide": ["n1"], "hide_scope": "sometimes"})


def test_inject_at_rank_one_keeps_top_k():
    wrapped = DegradedRetriever(ToyRetriever(), {"inject": [{"node_id": "n8", "rank": 1}]})
    chunks = wrapped.retrieve("q", 3)
    assert ids(chunks) == ["n8", "n1", "n2"]
    assert chunks[0]["injected"] and chunks[0]["text"] == "text of n8"


def test_inject_already_ranked_moves_not_duplicates():
    wrapped = DegradedRetriever(ToyRetriever(), {"inject": [{"node_id": "n2", "rank": 1}]})
    assert ids(wrapped.retrieve("q", 3)) == ["n2", "n1", "n3"]


def test_inject_unknown_node_raises():
    wrapped = DegradedRetriever(ToyRetriever(), {"inject": [{"node_id": "missing", "rank": 1}]})
    with pytest.raises(ValueError):
        wrapped.retrieve("q", 3)


def test_strip_relations_in_retrieve_and_fetch_only():
    wrapped = DegradedRetriever(ToyRetriever(), {"strip_relations": True})
    assert all(chunk["relations"] == {} for chunk in wrapped.retrieve("q", 3))
    assert wrapped.fetch("n1")["relations"] == {}
    assert wrapped.relations("n1") == {"rel": ["n2"]}


def test_base_chunks_not_mutated():
    base = ToyRetriever()
    wrapped = DegradedRetriever(base, {"strip_relations": True})
    wrapped.retrieve("q", 3)
    assert base.fetch("n1")["relations"] == {"rel": ["n2"]}


def test_spec_hash_changes_with_spec():
    a = [{"id": 1, "degradation": {"hide": ["n1"]}}]
    b = [{"id": 1, "degradation": {"hide": ["n2"]}}]
    assert spec_sha256(a) != spec_sha256(b)
    assert normalise_query("  A  b ") == "a b"
