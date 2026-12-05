"""Stage 10 regression gate, part 1: the product loop reproduces the Phase 2 D episodes.

The Phase 2 D cache records, for every Meridian query, each search the model asked
for, the evidence each search returned, the model's decisions and the final answer
(60/60 correct, frozen `c70e8a41...`). A replay provider feeds those recorded model
outputs to the product loop over the product retrieval engine. The product loop
must issue the same searches, get the same evidence, make the same number of model
calls, ground the same answers, and end with the recorded answer. Same answers on
the same items means the Phase 2 D accuracy (100%) is kept.

The live counterpart (the product loop calling Groq now) is
`scripts/product_regression.py --live`, recorded in docs/REASONING.md.
"""

import json
from pathlib import Path

import pytest

from app.llm.providers import Completion
from app.reasoning import loop as product_loop

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "experiment_architecture_cache_meridian-transit-v1_groq_D_8713432e7d64.json"
bench = pytest.importorskip("benchmark")


class ReplayProvider:
    """Returns the model outputs one recorded episode produced, in call order."""

    def __init__(self, row):
        self.outputs = []
        steps = [s for s in row["steps"] if isinstance(s.get("step"), int) and s["decision"] != "bounds_reached"]
        grounding = next((s for s in row["steps"] if s.get("step") == "grounding"), None)
        self.outputs += [s["decision"] for s in steps]
        if "answer" in row["cost"]["by_stage"]:
            self.outputs.append(grounding["answer_before_grounding"] if grounding else row["answer"])
        if grounding:
            self.outputs.append(row["answer"])
        self.calls = 0

    def generate(self, prompt):
        text = self.outputs[self.calls]
        self.calls += 1
        return Completion(text, "replay", "recorded", len(prompt) // 4, len(text) // 4, 0.0)


@pytest.fixture(scope="module")
def meridian():
    if not CACHE.exists():
        pytest.skip("Phase 2 D cache not present")
    corpus = bench.resolve_corpus("meridian-transit-v1")
    if not (ROOT / corpus["vector_db_path"]).exists():
        pytest.skip("Meridian stores not present")
    from app.reasoning.retrievers import NodeStoreRetriever

    rows = json.loads(CACHE.read_text(encoding="utf-8"))["rows"]
    return NodeStoreRetriever(bench.build_service(corpus)), rows


def test_templates_are_the_research_templates():
    rlm_loop = pytest.importorskip("rlm.loop")
    assert product_loop.TEMPLATE_HASHES == rlm_loop.TEMPLATE_HASHES


def test_phase2_d_episodes_replay_identically(meridian):
    retriever, rows = meridian
    assert len(rows) == 60
    mismatches, correct = [], 0
    for key, row in rows.items():
        provider = ReplayProvider(row)
        run = product_loop.run_loop(retriever, provider, row["question"], product_loop.Limits())
        recorded = [s for s in row["steps"] if isinstance(s.get("step"), int)]
        got = [s for s in run.steps if isinstance(s.get("step"), int)]
        same = (
            [(s["query"], s["retrieved"], s["new_evidence"]) for s in recorded]
            == [(s["query"], s["retrieved"], s["new_evidence"]) for s in got]
            and run.answer == row["answer"]
            and run.stop_reason == row["stop_reason"]
            and run.generation_calls == row["cost"]["generation_calls"] == provider.calls
            and run.retrieval_calls == row["cost"]["retrieval_calls"]
            and set(row["evidence_coverage"]["evidence_chunks"]) <= set(run.evidence_ids)
        )
        rec_ground = next((s for s in row["steps"] if s.get("step") == "grounding"), None)
        got_ground = next((s for s in run.steps if s.get("step") == "grounding"), None)
        same = same and (rec_ground is None) == (got_ground is None)
        if rec_ground and got_ground:
            same = same and rec_ground["cited_from_links"] == got_ground["cited_from_links"]
        if not same:
            mismatches.append(key)
        correct += bool(row["answer_evaluation"]["correct"]) and same
        assert not run.abstained or "INSUFFICIENT" in row["answer"].upper()
        assert run.input_tokens < product_loop.Limits().max_input_tokens
    assert mismatches == []
    assert correct == 60
