"""Stage 10 step 5 on knowledge bases: gate, relation verification, ambiguity, conflicts."""

import pytest

from app.reasoning.checks import kb as kbchecks
from app.reasoning.checks import pipeline
from app.reasoning.loop import format_evidence
from app.reasoning.retrievers import KBRetriever
from tests.test_ingestion import FakeEmbedder
from tests.test_ingestion_e2e import build

MAINT = b"""# Maintenance

## Inverters

Maintenance procedure MP-101 applies to the TX-440 traction inverter.

## Signals

Maintenance procedure MP-205 applies to the SG-12 signal relay.

## Depots

The North Signal Depot serves Harbour Row Station.
The South Yard Depot serves Kestrel Green Station.
The South Yard Depot serves Alder Vale Station.
"""
RATING_A = b"# Sheet A\n\nThe TX-440 inverter has a rating of 400 kilowatts.\n"
RATING_B = b"# Sheet B\n\nThe TX-440 inverter has a rating of 450 kilowatts.\n"


@pytest.fixture
def kb(tmp_path):
    svc = build(tmp_path, embedder=FakeEmbedder(dim=256))
    kb = svc.create_kb("ops", "")
    docs = {}
    for name, data in (("maint.md", MAINT), ("a.md", RATING_A), ("b.md", RATING_B)):
        docs[name] = svc.upload(name, data, kb["id"])[0]["id"]
    assert svc.run_pending() == 3
    return svc, kb["id"], docs


def prompt_for(svc, kb_id, question, top_k=8):
    chunks = KBRetriever(svc, kb_id).retrieve(question, top_k)
    return [f"Question: {question}\nEvidence:\n{format_evidence(chunks)}"]


def ids(registry, *names):
    return [registry.ids(n)[0] for n in names]


def test_registry_and_verdicts(kb):
    svc, kb_id, _ = kb
    ctx = pipeline.kb_context(svc, kb_id)
    reg, ver = ctx.registry, ctx.verifier
    assert reg.mentions("is mp-101 used on the tx‐440?") == set(ids(reg, "MP-101", "TX-440"))
    mp101, tx440, mp205, sg12 = ids(reg, "MP-101", "TX-440", "MP-205", "SG-12")
    key = f"applies_to:{reg.type_of(mp101)}:{reg.type_of(tx440)}"
    assert ver.verify(mp101, key, tx440)["status"] == "supported"
    wrong = ver.verify(mp101, key, sg12)
    assert wrong["status"] == "contradicted" and wrong["witness_names"] == [tx440]
    north, south = ids(reg, "North Signal Depot", "South Yard Depot")
    harbour, kestrel = ids(reg, "Harbour Row Station", "Kestrel Green Station")
    serves = f"serves:{reg.type_of(north)}:{reg.type_of(harbour)}"
    assert ver.verify(north, serves, harbour)["status"] == "supported"
    assert ver.verify(south, serves, harbour)["reason"] == "several_entities_stated_not_exhaustive"
    assert ver.verify(north, "nope:a:b", harbour)["status"] == "unverified"
    claims = ver.link_claims({("c1", "North Signal Depot serves", "Harbour Row Station")})
    assert claims == {(north, serves, harbour)}
    assert kbchecks.KBRelations(ver).relations(south)[serves] == sorted([kestrel, ids(reg, "Alder Vale Station")[0]])


def test_supported_answer_is_kept(kb):
    svc, kb_id, _ = kb
    q = "Which procedure applies to the TX-440 traction inverter?"
    out = pipeline.run_checks(
        pipeline.kb_context(svc, kb_id), "MP-101 applies to the TX-440.", q, prompt_for(svc, kb_id, q)
    )
    assert out["status"] == "answered" and out["final_answer"] == "MP-101 applies to the TX-440."
    assert out["checks"]["gate"]["decision"] == "pass" and out["checks"]["relver"]["decision"] == "keep"


def test_unsupported_relation_is_blocked(kb):
    svc, kb_id, _ = kb
    q = "Which procedure applies to the TX-440 traction inverter?"
    out = pipeline.run_checks(
        pipeline.kb_context(svc, kb_id), "MP-205 applies to the TX-440.", q, prompt_for(svc, kb_id, q)
    )
    assert out["status"] == "abstained" and out["final_answer"] == pipeline.ABSTAIN
    assert out["checks"]["relver"]["unverified"] == ["MP-205"] and "not stated" in out["reason"]


def test_wrong_graph_link_is_contradicted_by_the_text(kb):
    """R2'b on a knowledge base: a wrong link in the evidence, followed by the model, is caught."""
    svc, kb_id, _ = kb
    q = "Which procedure applies to the TX-440 traction inverter?"
    prompts = [
        f"Question: {q}\nEvidence:\n[1] (c1) The TX-440 traction inverter is in the depot."
        " Links: MP-205 applies_to -> TX-440\n[2] (c2) Maintenance procedure MP-205 applies to the SG-12 signal relay."
    ]
    out = pipeline.run_checks(pipeline.kb_context(svc, kb_id), "MP-205 applies to the TX-440.", q, prompts)
    assert out["status"] == "abstained" and out["checks"]["relver"]["contradicted"] == ["MP-205"]
    path = out["checks"]["relver"]["entities"]["MP-205"]["path"]
    assert path[0]["status"] == "contradicted" and path[0]["source"] == "link"


def test_gate_blocks_names_not_in_evidence(kb):
    svc, kb_id, _ = kb
    q = "Which procedure applies to the TX-440 traction inverter?"
    prompts = [f"Question: {q}\nEvidence:\n[1] (x) The TX-440 traction inverter is serviced yearly."]
    out = pipeline.run_checks(pipeline.kb_context(svc, kb_id), "MP-101.", q, prompts)
    assert out["status"] == "abstained" and out["checks"]["gate"]["unsupported"] == ["MP-101"]
    assert "MP-101" in out["reason"]


def test_relation_verify_flag(kb):
    svc, kb_id, _ = kb
    q = "Which procedure applies to the TX-440 traction inverter?"
    out = pipeline.run_checks(
        pipeline.kb_context(svc, kb_id),
        "MP-205 applies to the TX-440.",
        q,
        prompt_for(svc, kb_id, q),
        relation_verify=False,
    )
    assert "relver" not in out["checks"] and out["status"] == "answered"


def test_ambiguous_answer_is_enumerated(kb):
    svc, kb_id, _ = kb
    q = "Which station does the South Yard Depot serve?"
    out = pipeline.run_checks(pipeline.kb_context(svc, kb_id), "Kestrel Green Station.", q, prompt_for(svc, kb_id, q))
    assert out["status"] == "ambiguous"
    assert "Alder Vale Station" in out["final_answer"] and "Kestrel Green Station" in out["final_answer"]


def test_conflicting_documents_are_flagged(kb):
    svc, kb_id, docs = kb
    q = "What is the rating of the TX-440 inverter?"
    out = pipeline.run_checks(
        pipeline.kb_context(svc, kb_id), "The TX-440 has a rating of 400 kilowatts.", q, prompt_for(svc, kb_id, q)
    )
    assert out["status"] == "conflict" and "states 400 kilowatt" in out["final_answer"]
    assert "states 450 kilowatt" in out["final_answer"]
    only_a = pipeline.kb_context(svc, kb_id, [docs["a.md"]])
    out = pipeline.run_checks(
        only_a,
        "The TX-440 has a rating of 400 kilowatts.",
        q,
        [f"Question: {q}\nEvidence:\n[1] (a) The TX-440 inverter has a rating of 400 kilowatts."],
    )
    assert out["status"] == "answered"


def test_abstaining_answer_skips_checks(kb):
    svc, kb_id, _ = kb
    out = pipeline.run_checks(pipeline.kb_context(svc, kb_id), "INSUFFICIENT EVIDENCE", "q", [])
    assert out["status"] == "abstained" and out["reason"] == "model_abstained"


def test_kb_context_follows_document_changes(kb):
    svc, kb_id, docs = kb
    first = pipeline.kb_context(svc, kb_id)
    assert pipeline.kb_context(svc, kb_id) is first
    svc.delete(docs["b.md"])
    assert pipeline.kb_context(svc, kb_id) is not first
