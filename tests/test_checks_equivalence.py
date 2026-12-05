"""Stage 10 regression gate, part 2: the ported checks decide exactly as the research checks.

Inputs are the recorded rows the research validated the checks on:

- R6 Part A: the 192 recorded D answers with their prompts (Phase 2, R1, R2'/R2'b,
  R3, R4), including every R2'b wrong-relation item;
- R7 live (47: idx re-runs, the ambiguity set, the conflict set) and R8 live (24,
  including the held-out r8d conflicts), each with its recorded answer and prompts.

For every row, relver-1.1, amb-1.0, cf-1.1 and the schema gate run twice on the
same answer, question, prompts, schema, texts and retriever: once from `rlm/`,
once from `app/reasoning/checks/`. The outputs must be equal, field for field.
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("benchmark")
r7 = pytest.importorskip("experiments.closure_r7")
r8 = pytest.importorskip("experiments.closure_r8")

from app.reasoning.checks import ambiguity as p_amb  # noqa: E402
from app.reasoning.checks import conflict as p_cf  # noqa: E402
from app.reasoning.checks import gate as p_gate  # noqa: E402
from app.reasoning.checks import relver as p_rv  # noqa: E402
from rlm import ambiguity as r_amb  # noqa: E402
from rlm import conflict_v11 as r_cf  # noqa: E402
from rlm import relation_verifier_v11 as r_rv  # noqa: E402
from rlm import robustness_scoring_r4 as r4s  # noqa: E402

r6 = r7.r6


@pytest.fixture(scope="module")
def ctx():
    for path in ("db/chroma_db_bench_meridian", "db/chroma_db_bench_northvale"):
        if not (ROOT / path).exists():
            pytest.skip(f"{path} not present")
    return r7.Context()


class Product:
    """Product registries, verifiers and graphs over the same schema and texts as the research Context."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.registries = {}
        self.graphs = {}

    def registry(self, corpus):
        # The conflict corpus is switched per item (R8: r7d / r8d stores), so key by its texts.
        texts = self.ctx.conflict()["texts"] if corpus == "conflict" else self.ctx.texts[corpus]
        key = (corpus, id(texts))
        if key not in self.registries:
            schema = self.ctx.schema["meridian" if corpus == "conflict" else corpus]
            self.registries[key] = (texts, p_rv.Registry(schema, texts))
        return self.registries[key][1]

    def verifier(self, retriever, corpus):
        def fetch_text(node):
            chunk = retriever.fetch(node)
            return chunk.get("text") if chunk else None

        schema = self.ctx.schema["meridian" if corpus == "conflict" else corpus]
        return p_rv.Verifier(schema, self.registry(corpus), fetch_text, retriever.relations)

    def graph(self, retriever, corpus):
        key = id(retriever)
        if key not in self.graphs or self.graphs[key][0] is not retriever:
            self.graphs[key] = (retriever, p_amb.Graph(retriever, self.registry(corpus).types))
        return self.graphs[key][1]


def compare(ctx, product, corpus, retriever, question, answer, prompts):
    """Every check, research vs product, on one row. Returns the mismatching check names."""
    bad = []
    r_ver, p_ver = ctx.verifier(retriever, corpus), product.verifier(retriever, corpus)
    rel_r = r_rv.verify_answer(answer, question, prompts, r_ver)
    rel_p = p_rv.verify_answer(answer, question, prompts, p_ver)
    if rel_r != rel_p:
        bad.append("relver")
    final = rel_r["final_answer"]
    amb_r = r_amb.check(final, question, r_ver, retriever, ctx.graph(retriever, corpus))
    amb_p = p_amb.check(final, question, p_ver, retriever, product.graph(retriever, corpus))
    if amb_r != amb_p:
        bad.append("amb")
    registry_r, registry_p = ctx.registry_for(corpus), product.registry(corpus)
    if r_cf.check(amb_r["final_answer"], question, prompts, registry_r) != p_cf.check(
        amb_r["final_answer"], question, prompts, registry_p
    ):
        bad.append("cf")
    received = p_gate.received_evidence(prompts)["text"].split("\n")
    if r4s.schema_gate(answer, question, received, registry_r) != p_gate.schema_gate(
        answer, question, received, registry_p
    ):
        bad.append("gate")
    if registry_r.labels != registry_p.labels or registry_r.aliases != registry_p.aliases:
        bad.append("registry")
    cf_p = p_cf.check(amb_r["final_answer"], question, prompts, registry_p)
    return bad, {**rel_p, "decisions": {rel_p["decision"], amb_p["decision"], cf_p["decision"]}}


def test_part_a_rows_including_r2b(ctx):
    product = Product(ctx)
    rows = r6.part_a_rows(ctx.r6)
    assert len(rows) == 192
    mismatches, r2_blocked, decisions = {}, 0, set()
    for row in rows:
        bad, rel = compare(
            ctx, product, row["corpus"], row["retriever"], row["question"], row["D"]["answer"], row["D_prompts"]
        )
        decisions |= rel["decisions"]
        if bad:
            mismatches[f"{row['source']}:{row['id']}"] = bad
        if row["source"] == "R2" and rel["decision"] in ("abstain", "drop"):
            r2_blocked += 1
    assert mismatches == {}
    assert {"keep", "abstain", "drop"} <= decisions
    recorded = json.loads((ROOT / "experiment_r7_offline.json").read_text(encoding="utf-8"))["rows"]
    recorded_r2 = sum(
        1
        for r in recorded
        if r["source"] == "R2" and (r["checks"]["relver11"] or {}).get("decision") in ("abstain", "drop")
    )
    assert r2_blocked == recorded_r2 > 0


@pytest.mark.parametrize(
    "runner, live_file", [(r7, "experiment_r7_live_groq_frozen.json"), (r8, "experiment_r8_live_groq_frozen.json")]
)
def test_live_rows(ctx, runner, live_file):
    if runner is r8:
        ctx = r8.Context()
    product = Product(ctx)
    live = json.loads((ROOT / live_file).read_text(encoding="utf-8"))["live"]["rows"]
    rows_by_key = {(r["source"], r["id"]): r for r in r6.part_a_rows(ctx.r6)}
    mismatches, decisions = {}, set()
    for row in live:
        if not row.get("raw"):
            continue
        spec = {k: row[k] for k in ("part", "source", "id")}
        target = runner.resolve(ctx, spec, rows_by_key)
        bad, rel = compare(
            ctx,
            product,
            target["corpus"],
            target["retriever"],
            target["question"],
            row["raw"]["answer"],
            row["raw"]["prompts"],
        )
        decisions |= rel["decisions"]
        if bad:
            mismatches[f"{spec['part']}:{spec['id']}"] = bad
    assert len(live) > 20 and mismatches == {}
    assert "flag" in decisions  # the conflict sets exercise cf-1.1
    if runner is r7:
        assert "enumerate" in decisions  # the ambiguity set exercises amb-1.0


def test_pipeline_equals_research_i_plus(ctx):
    """The product pipeline (schema gate everywhere) gives the research I+ final answer on all 192 rows."""
    from app.reasoning.checks import pipeline

    contexts = {}
    mismatches = []
    for row in r6.part_a_rows(ctx.r6):
        key = (row["corpus"], id(row["retriever"]))
        if key not in contexts:
            contexts[key] = (
                row["retriever"],
                pipeline.corpus_context(r7.SCHEMA11[row["corpus"]], ctx.texts[row["corpus"]], row["retriever"]),
            )
        out = pipeline.run_checks(contexts[key][1], row["D"]["answer"], row["question"], row["D_prompts"])
        reference = r7.system(ctx, row, row["D"]["answer"], row["D_prompts"])["finals"]["I+"]
        if out["final_answer"] != reference:
            mismatches.append(f"{row['source']}:{row['id']}")
        if row["source"] == "R2" and reference != row["D"]["answer"]:
            assert out["status"] in ("abstained", "corrected")
    assert mismatches == []
