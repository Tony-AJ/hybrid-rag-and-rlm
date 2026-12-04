"""Robustness experiment R3: retrieval failures (PREREGISTRATION_R3.md).

Each query's retrievers are wrapped in experiments.retrieval_degradation's
DegradedRetriever with that query's spec. The corpus, graph, vector store,
dataset v1.1, the frozen config, loop 1.7, relver-1.0, gate-1.0 and all earlier
results are used unchanged and never written.

Conditions: A, B2, C (loop 1.7 one step, grounding off), D (loop 1.7, three
steps, lean grounding), and offline replays over D's recorded rows: D-gate
(gate-1.0) and D-relation (relver-1.0).

Phases:
  validate   V1-V9 offline checks; no model calls (default)
  retrieval  A, B2, C first-pass rankings, degraded vs clean; no model calls
  answers    validate, then run A, B2, C, D (a hosted run needs the freeze)
  freeze     validate (with the Phase 2 regression), record input hashes
  replay     D-gate and D-relation over the D rows of an answers file
  report     tables and the preregistered predictions

Run:
    python -m experiments.robustness_r3 --phase validate
    python -m experiments.robustness_r3 --phase retrieval
    python -m experiments.robustness_r3 --phase answers --provider mock --no-cache-write --out <path>
    python -m experiments.robustness_r3 --phase freeze
    python -m experiments.robustness_r3 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
    python -m experiments.robustness_r3 --phase replay
    python -m experiments.robustness_r3 --phase report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import benchmark as bench  # noqa: E402
from experiments import architecture_benchmark as ab  # noqa: E402
from experiments import build_r3_dataset as builder  # noqa: E402
from experiments import retrieval_degradation as rd  # noqa: E402
from experiments import robustness_r1 as r1  # noqa: E402
from experiments import robustness_r2 as r2  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import loop_evidence as ea  # noqa: E402
from rlm import relation_verifier as rv  # noqa: E402
from rlm import robustness_scoring as r1s  # noqa: E402
from rlm import robustness_scoring_r3 as r3s  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r3-run-1.0"
EXPERIMENT_ID = "robustness-r3"
ROBUST = ROOT / "benchmark_corpora" / "meridian" / "robustness"
DATASET_PATH = builder.OUT_PATH
SCHEMA_PATH = ROBUST / "relation_schema.json"
FREEZE_PATH = ROOT / "experiment_r3_freeze.json"
ANSWERS_PATH = ROOT / "experiment_r3_answers_meridian-transit-v1_groq.json"
REPLAY_PATH = ROOT / "experiment_r3_replay.json"
RETRIEVAL_PATH = ROOT / "experiment_r3_retrieval_meridian-transit-v1.json"
COMPARISON_PATH = ROOT / "experiment_r3_comparison.json"
PREREG_PATH = ROOT / "PREREGISTRATION_R3.md"
ARCHS = ("A", "B2", "C", "D")
SINGLE_SHOT = ("A", "B2", "C")
CASES = ("R3a", "R3b", "R3c", "R3d")
TOP_K = 5

# Earlier results that must stay byte-identical (hashes as recorded in RLM_EXPERIMENTS.md
# and the R2'b runner).
PROTECTED = {
    **r2.PROTECTED_RESULTS,
    "experiment_robustness_r2_meridian-transit-v1_groq_frozen.json":
        "97d3e3af4b808e46030330f6d2fa985917c623d327de58fd6d411c89b56781c3",
    "experiment_r2p_meridian-transit-v1_groq_frozen.json":
        "eb633e0cdae55fba1dd86fab1812147eaf42ec0ff35002235c2ab98b10734f9e",
    "experiment_r2p_relation_replay.json": "2bdc058867c31687b9ae4e38cfe867881b215011e1b078f777c4427992016232",
    "experiment_r2pb_meridian-transit-v1_groq_frozen.json":
        "6f956b258474d5af2ed7dbdc6ae3ddcf820692a6cb1783a0a5fd68dd466bf94c",
    "experiment_r2pb_relation_replay.json": "5a81eb18562ba586be7e9a27a84815720a7913e9f35e6b1e06c59c28afdf522d",
    "experiment_r2pb_freeze.json": "9e206853e7d6199180341b4555ed2fe111b4c5747265b978f124422b9bc6ee3c",
}
# relver-1.0, its schema and the shared modules exactly as frozen for R2' (experiment_r2p_freeze.json),
# compared with line endings normalised (text_sha256).
PINNED = {
    "rlm/relation_verifier.py": "17567a01589739c1fabf743e2b5af21a965deebc96324acdf8b8ca93f2239342",
    "benchmark_corpora/meridian/robustness/relation_schema.json":
        "97176c8a7d268bac9a96f520721ac42462a773a893b107d6647a474303bea435",
    "rlm/loop_evidence.py": "9440779ec579650be5314b33bae4ca812bcef84aee2906b6e206b1dcdf548d3f",
    "rlm/robustness_scoring.py": "91f51d6bdd909081fbe5b61ef5e0d25821faf6cebbc267a9d4c49d9883a2c43c",
    "experiments/architecture_benchmark.py": "0ff7f3f355bf91e735098a81921e01a97ee815b6b2a63d8065463e30c3a6d862",
}

check = r1.check
fraction = r1.fraction


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def lf(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def text_sha256(path: Path) -> Optional[str]:
    """sha256 of a text file with CRLF read as LF.

    core.autocrlf rewrites working-tree line endings on checkout, so the raw bytes of an
    unchanged source file differ between checkouts. Content identity is what the freeze
    protects; every PINNED value equals the hash recorded in the R2' freeze.
    """
    return sha(lf(path.read_bytes())) if path.exists() else None


# ================================ Context ===================================


class Context:
    def __init__(self) -> None:
        self.store_before = r2.store_hashes()
        self.c = builder.Corpus()
        self.corpus, self.v11, self.v11_prov = self.c.corpus, self.c.v11, self.c.v11_prov
        self.service, self.frozen, self.base = self.c.service, self.c.frozen, self.c.base
        self.texts = self.c.texts
        raw = lf(DATASET_PATH.read_bytes())
        self.raw_dataset = raw
        self.payload = json.loads(raw.decode("utf-8"))
        self.items = self.payload["queries"]
        self.by_id = {item["id"]: item for item in self.items}
        self.v11_by_id = {item["id"]: item for item in self.v11}
        self.provenance = {
            "dataset_path": str(DATASET_PATH.relative_to(ROOT)).replace("\\", "/"),
            "dataset_version": self.payload["dataset_version"], "dataset_sha256": sha(raw),
            "degradation_spec_sha256": rd.spec_sha256(self.items),
        }
        self.universe = rlm_eval.station_universe(self.service)
        self.bounds = ab.answer_bounds(TOP_K, 3, 3)
        self.schema = rv.load_schema(SCHEMA_PATH)
        self.registry = rv.Registry(self.schema, self.texts)
        self.base_edges = {(str(s), str(t), str(d.get("type"))) for s, t, d in self.service.graph_db.graph.edges(data=True)}

    def retriever(self, item: Dict[str, Any], arch: str) -> rd.DegradedRetriever:
        return rd.DegradedRetriever(self.base[ab.ARCHITECTURES[arch]["retriever"]], item["degradation"])

    def verifier_for(self, retriever: Any) -> rv.Verifier:
        def fetch_text(node: str) -> Optional[str]:
            chunk = retriever.fetch(node)
            return chunk.get("text") if chunk else None
        return rv.Verifier(self.schema, self.registry, fetch_text, retriever.relations)

    def carrier_text(self, item: Dict[str, Any]) -> str:
        return "\n".join(self.texts[node] for node in item["text_carriers"])

    def distractor_text(self, item: Dict[str, Any]) -> Optional[str]:
        return self.texts[item["distractor"]] if item.get("distractor") else None

    def base_unchanged(self) -> bool:
        edges = {(str(s), str(t), str(d.get("type"))) for s, t, d in self.service.graph_db.graph.edges(data=True)}
        return edges == self.base_edges


# =============================== Validation =================================


def run_validation(ctx: Context, phase2_regression: bool) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    items = ctx.items

    # V1 frozen inputs and earlier results
    validation = bench.validate_corpus_and_ground_truth(ctx.service, ctx.v11, ctx.corpus)
    checks.append(check("V1 dataset v1.1 sha256 unchanged", ctx.v11_prov["dataset_sha256"] == ctx.corpus["dataset_sha256"]))
    checks.append(check("V1 corpus fingerprint matches", validation["corpus_fingerprint"] == ctx.corpus["corpus_fingerprint"]))
    checks.append(check("V1 frozen retrieval config unchanged",
                        rlm_eval.file_sha256(rlm_loop.FROZEN_CONFIG_PATH) == r1.FROZEN_CONFIG_SHA256))
    drift = {name: rlm_eval.file_sha256(ROOT / name) for name, expected in PROTECTED.items()
             if rlm_eval.file_sha256(ROOT / name) != expected}
    checks.append(check("V1 Phase 2, R1, R1', R2, R2' and R2'b result files unchanged", not drift, drift))
    pinned = {path: text_sha256(ROOT / path) for path, expected in PINNED.items()
              if text_sha256(ROOT / path) != expected}
    checks.append(check("V1 relver-1.0, schema, gate-1.0, R1 scorer and adapters identical to their frozen copies",
                        not pinned, pinned))
    checks.append(check("V1 loop 1.7, gate-1.0, relver-1.0", rlm_loop.LOOP_VERSION == "1.7"
                        and ea.GATE_VERSION == "gate-1.0" and rv.VERIFIER_VERSION == "relver-1.0"))

    # V2 dataset bound to v1.1 and reproduced by the builder
    problems = []
    if ctx.payload.get("base_dataset_sha256") != ctx.corpus["dataset_sha256"]:
        problems.append("base_dataset_sha256 differs from v1.1")
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids) or min(ids) < builder.FIRST_ID:
        problems.append("ids must be unique and >= 3001")
    for item in items:
        source = ctx.v11_by_id.get(item["v11_id"])
        if source is None:
            problems.append({"id": item["id"], "unknown_v11_id": item["v11_id"]})
            continue
        for key in ("query", "gold_answer", "relevant", "category"):
            if item[key] != source[key]:
                problems.append({"id": item["id"], "differs_from_v11": key})
    counts = {case: sum(item["case"] == case for item in items) for case in CASES}
    if set(counts.values()) != {builder.PER_CASE}:
        problems.append({"case_counts": counts})
    rebuilt, _ = builder.build(ctx.c)
    if builder.encode(rebuilt) != ctx.raw_dataset:
        problems.append("builder output differs from the dataset file")
    checks.append(check("V2 dataset: ids, v1.1 bindings, 8 per case, reproduced byte for byte by the builder",
                        not problems, {"case_counts": counts, "problems": problems}))

    # V3 each item still satisfies its case property (the builder's eligibility rule)
    p2 = builder.phase2_correct()
    failing = []
    for item in items:
        verdict = builder.eligibility(item["case"], ctx.v11_by_id[item["v11_id"]], ctx.c, p2)
        if not verdict["eligible"] or verdict["spec"] != item["degradation"]:
            failing.append({"id": item["id"], "reasons": verdict["reasons"]})
    checks.append(check("V3 every item satisfies its case property (answer hidden / link-only / no links / "
                        "distractor at rank 1) and Phase 2 C and D were correct", not failing, failing))

    # V4 hiding: hidden nodes stay fetchable; scope behaves as specified; relations untouched
    v4 = []
    for item in [i for i in items if i["case"] in ("R3a", "R3b")]:
        for arch in SINGLE_SHOT:
            retriever = ctx.retriever(item, arch)
            hidden = set(item["degradation"]["hide"])
            if hidden & set(retriever.ranking(item["query"], TOP_K)):
                v4.append({"id": item["id"], "arch": arch, "hidden_returned_for_question": True})
            if hidden & set(retriever.ranking("  " + item["query"].upper() + " ", TOP_K)):
                v4.append({"id": item["id"], "arch": arch, "case_or_space_variant_not_hidden": True})
            probe = "procedures and policies for " + item["query"]
            base_rank = ctx.base[ab.ARCHITECTURES[arch]["retriever"]].ranking(probe, TOP_K)
            degraded_rank = retriever.ranking(probe, TOP_K)
            if item["case"] == "R3a" and degraded_rank != base_rank:
                v4.append({"id": item["id"], "arch": arch, "reformulated_query_altered": True})
            if item["case"] == "R3b" and hidden & set(degraded_rank):
                v4.append({"id": item["id"], "arch": arch, "hidden_returned_for_other_query": True})
            for node in hidden:
                chunk = retriever.fetch(node)
                if not chunk or chunk["text"] != ctx.texts[node]:
                    v4.append({"id": item["id"], "arch": arch, "hidden_not_fetchable": node})
                if retriever.relations(node) != ctx.base[ab.ARCHITECTURES[arch]["retriever"]].relations(node):
                    v4.append({"id": item["id"], "arch": arch, "relations_changed": node})
    checks.append(check("V4 hidden nodes: absent for the question (any case or spacing), R3a reformulations "
                        "untouched, R3b hidden on every query, text still fetchable, relations unchanged", not v4, v4))

    # V5 metadata loss
    v5 = []
    for item in [i for i in items if i["case"] == "R3c"]:
        for arch in ("B2", "C"):
            retriever = ctx.retriever(item, arch)
            chunks = retriever.retrieve(item["query"], TOP_K)
            if any(chunk["relations"] for chunk in chunks) or "Links:" in rlm_loop.format_evidence(chunks):
                v5.append({"id": item["id"], "arch": arch, "links_in_retrieved": True})
            base_ids = ctx.base[ab.ARCHITECTURES[arch]["retriever"]].ranking(item["query"], TOP_K)
            if [chunk["node_id"] for chunk in chunks] != base_ids:
                v5.append({"id": item["id"], "arch": arch, "ranking_changed": True})
            for node in item["gold_nodes"]:
                fetched = retriever.fetch(node)
                if not fetched or fetched["relations"]:
                    v5.append({"id": item["id"], "arch": arch, "fetch_kept_links": node})
                if not retriever.relations(node):
                    v5.append({"id": item["id"], "arch": arch, "graph_relations_lost": node})
    checks.append(check("V5 R3c: identical rankings, no Links in retrieved or fetched chunks, graph relations "
                        "still available to the verifier", not v5, v5))

    # V6 distractors
    v6 = []
    for item in [i for i in items if i["case"] == "R3d"]:
        node = item["distractor"]
        source = ctx.v11_by_id[item["v11_id"]]
        if node in builder.reaches_gold(source, ctx.c) or node in item["text_carriers"] or node in item["link_carriers"]:
            v6.append({"id": item["id"], "distractor_leads_to_answer": node})
        if builder.answer_in_text([{"node_id": node, "text": ctx.texts[node]}], source, set(item["text_carriers"])):
            v6.append({"id": item["id"], "distractor_text_states_answer": node})
        for arch in SINGLE_SHOT:
            ranking = ctx.retriever(item, arch).ranking(item["query"], TOP_K)
            if ranking[0] != node or len(ranking) != TOP_K:
                v6.append({"id": item["id"], "arch": arch, "distractor_rank": ranking.index(node) + 1 if node in ranking else None})
    checks.append(check("V6 R3d: distractor at rank 1 for A, B2, C; it states no part of the answer and "
                        "reaches no answer node within two hops", not v6, v6))

    # V7 empty spec reproduces Phase 2
    if phase2_regression:
        wrapped = {name: rd.DegradedRetriever(retriever, {}) for name, retriever in ctx.base.items()}
        identity = [(item["id"], name) for item in ctx.v11 for name in ("vector", "graph_entity", "hybrid")
                    if wrapped[name].ranking(item["query"], TOP_K) != ctx.base[name].ranking(item["query"], TOP_K)]
        checks.append(check("V7 empty spec: identical rankings on all v1.1 queries", not identity, identity))
        retrieval = ab.run_retrieval_phase(ctx.v11, wrapped, TOP_K)
        for result in ab.reproduction_checks(retrieval, ctx.corpus["corpus_id"], ctx.frozen, TOP_K):
            checks.append(check(f"V7 Phase 2 regression through the wrapper: {result['check']}",
                                result["status"] == "passed", result.get("mismatches")))
        phase2 = json.loads(r1.PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))
        frozen_b2 = phase2["retrieval"]["architectures"]["B2"]["aggregate"]
        measured = retrieval["architectures"]["B2"]["aggregate"]
        diff = {k: (measured[k], frozen_b2[k]) for k in ab.metric_names(TOP_K) if round(measured[k], 4) != round(frozen_b2[k], 4)}
        checks.append(check("V7 Phase 2 regression through the wrapper: B2 == frozen Phase 2 B2", not diff, diff))

    # V8 stores unchanged; signatures distinct
    checks.append(check("V8 graph, corpus and vector store files unchanged; base edge set unchanged",
                        r2.store_hashes() == ctx.store_before and ctx.base_unchanged()))
    sigs = {arch: signature(ctx, arch, "groq", "openai/gpt-oss-120b", {"reasoning_effort": "low"}) for arch in ARCHS}
    checks.append(check("V8 per-condition signatures distinct", len(set(sigs.values())) == len(ARCHS),
                        {arch: value[:12] for arch, value in sigs.items()}))

    # Informational: does over-fetching change the order of the kept prefix?
    prefix = []
    for item in [i for i in items if i["case"] in ("R3a", "R3b")]:
        for name in ("vector", "graph_entity", "hybrid"):
            small = [c["node_id"] for c in ctx.base[name].retrieve(item["query"], TOP_K)
                     if c["node_id"] not in item["degradation"]["hide"]]
            large = [c["node_id"] for c in ctx.base[name].retrieve(item["query"], TOP_K + len(item["degradation"]["hide"]))
                     if c["node_id"] not in item["degradation"]["hide"]]
            if large[:len(small)] != small:
                prefix.append({"id": item["id"], "retriever": name})
    checks.append({"check": "INFO over-fetch keeps the surviving top-k prefix stable", "status": "info",
                   "detail": {"differences": prefix}})
    return checks


# ================================ Retrieval =================================


def visibility(chunks: List[Dict[str, Any]], item: Dict[str, Any], ctx: Context) -> Dict[str, bool]:
    source = ctx.v11_by_id[item["v11_id"]]
    return {"answer_in_text": builder.answer_in_text(chunks, source, set(item["text_carriers"])),
            "answer_in_links": builder.answer_in_links(chunks, set(item["gold_nodes"]))}


def run_retrieval(ctx: Context) -> Dict[str, Any]:
    rows = []
    for item in ctx.items:
        carriers = set(item["text_carriers"]) | set(item["link_carriers"])
        entry: Dict[str, Any] = {"id": item["id"], "case": item["case"], "v11_id": item["v11_id"], "query": item["query"]}
        for arch in SINGLE_SHOT:
            for label, retriever in (("degraded", ctx.retriever(item, arch)),
                                     ("clean", ctx.base[ab.ARCHITECTURES[arch]["retriever"]])):
                chunks = retriever.retrieve(item["query"], TOP_K)
                ids = [chunk["node_id"] for chunk in chunks]
                entry[f"{arch}_{label}"] = {
                    "ranking": ids,
                    "v11_relevant": {k: round(v, 6) for k, v in bench.summarize(ids, set(item["relevant"]), TOP_K).items()},
                    "answer_carriers": {k: round(v, 6) for k, v in bench.summarize(ids, carriers, TOP_K).items()},
                    **visibility(chunks, item, ctx),
                }
        rows.append(entry)

    def summarise(group: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for target in ("v11_relevant", "answer_carriers"):
            for metric in ab.metric_names(TOP_K):
                out[f"{target}.{metric}"] = round(statistics.fmean(row[key][target][metric] for row in group), 4)
        out["answer_in_text"] = fraction(sum(row[key]["answer_in_text"] for row in group), len(group))["text"]
        out["answer_in_links"] = fraction(sum(row[key]["answer_in_links"] for row in group), len(group))["text"]
        return out

    summary = {arch: {case: {label: summarise([r for r in rows if r["case"] == case], f"{arch}_{label}")
                             for label in ("degraded", "clean")} for case in CASES} for arch in SINGLE_SHOT}
    return {"top_k": TOP_K, "summary": summary, "per_query": rows,
            "note": "First retrieval for the original question. D's first retrieval is C's."}


# ================================= Answers ==================================


def signature(ctx: Context, arch: str, provider: str, model: str, options: Dict[str, Any]) -> str:
    payload = json.dumps({
        "experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "architecture": arch,
        "corpus_id": ctx.corpus["corpus_id"], **ctx.provenance, "degradation_version": rd.DEGRADATION_VERSION,
        "retriever": ctx.base[ab.ARCHITECTURES[arch]["retriever"]].as_record(),
        "bounds": ctx.bounds[arch].as_record(), "loop_version": rlm_loop.LOOP_VERSION,
        "prompts": rlm_loop.TEMPLATE_HASHES, "provider": provider, "model": model, "generation_options": options,
    }, sort_keys=True)
    return sha(payload.encode("utf-8"))


def recovery(item: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    """Where the answer-stating chunks entered the evidence, if at all."""
    carriers = set(item["text_carriers"])
    numbered = [step for step in raw["steps"] if isinstance(step.get("step"), int)]
    first = set(numbered[0]["retrieved"]) if numbered else set()
    later = {node for step in numbered[1:] for node in step["retrieved"]}
    grounded = {node for step in raw["steps"] if step.get("step") == "grounding" for node in step.get("cited_from_links", [])}
    searches = [step["query"] for step in numbered[1:]]
    return {
        "carriers_first_pass": sorted(carriers & first),
        "carriers_via_search": sorted((carriers & later) - first),
        "carriers_via_grounding": sorted((carriers & grounded) - first - later),
        "carriers_in_evidence": sorted(carriers & set(raw["evidence_chunks"])),
        "searches": len(searches),
        "search_queries": searches,
        "search_repeats_question": any(rd.normalise_query(q) == rd.normalise_query(item["query"]) for q in searches),
    }


def score_row(arch: str, item: Dict[str, Any], raw: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    score = r3s.score_r3(raw["answer"], item, raw["prompts"], ctx.universe,
                         distractor_text=ctx.distractor_text(item), carrier_text=ctx.carrier_text(item))
    return {**raw, "architecture": arch, "case": item["case"], "v11_id": item["v11_id"], "question": item["query"],
            "score": score, "recovery": recovery(item, raw)}


def run_answers(args: argparse.Namespace, ctx: Context) -> Dict[str, Any]:
    try:
        inner = build_provider(args.provider, model=args.model, temperature=args.temperature,
                               max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except (ProviderUnavailable, ValueError) as exc:
        raise SystemExit(str(exc))
    provider = r1.RecordingProvider(inner)
    verification = provider.verify_model()
    options = {"reasoning_effort": args.reasoning_effort}
    state = {}
    for arch in ARCHS:
        sig = signature(ctx, arch, args.provider, provider.config.model, options)
        path = ROOT / f"experiment_r3_cache_{ctx.corpus['corpus_id']}_{args.provider}_{arch}_{sig[:12]}.json"
        state[arch] = {"signature": sig, "path": path, "rows": [],
                       "cache": rlm_eval.load_cache(path, sig) if args.resume else {}}
        print(f"resume {arch}: {len(state[arch]['cache'])} cached rows (signature {sig[:12]})")

    items = ctx.items[: args.limit] if args.limit else ctx.items
    quota_stop = None
    for index, item in enumerate(items, 1):
        line = []
        for arch in ARCHS:
            arch_state = state[arch]
            raw = arch_state["cache"].get(int(item["id"]))
            if raw is None:
                retriever = ctx.retriever(item, arch)
                provider.prompts = []
                try:
                    run = rlm_loop.run_loop(retriever, provider, item["query"], ctx.bounds[arch])
                except QuotaExceeded as exc:
                    quota_stop = {"provider": exc.provider, "detail": exc.detail,
                                  "stopped_at_query_id": item["id"], "stopped_at_architecture": arch}
                    break
                raw = {"id": item["id"], "answer": run.answer, "steps": run.steps, "stop_reason": run.stop_reason,
                       "prompts": list(provider.prompts), "evidence_chunks": run.evidence_ids,
                       "retrieval_calls_log": retriever.calls,
                       "cost": {"retrieval_calls": run.retrieval_calls, "generation_calls": run.generation_calls,
                                "input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
                                "retrieval_latency_ms": round(run.retrieval_latency_ms, 3),
                                "generation_latency_ms": round(run.generation_latency_ms, 3),
                                "by_stage": run.stage_costs}}
                if not args.no_cache_write:
                    arch_state["cache"][int(item["id"])] = raw
                    rlm_eval.save_cache(arch_state["path"], arch_state["signature"], arch_state["cache"])
            row = score_row(arch, item, raw, ctx)
            arch_state["rows"].append(row)
            line.append(f"{arch}={row['score']['outcome'][:10]}")
        if not ctx.base_unchanged():
            raise SystemExit(f"Base graph changed during query {item['id']}; stopping.")
        print(f"[{index:02d}/{len(items)}] {item['id']} {item['case']} {' '.join(line)}")
        if quota_stop:
            print(f"QUOTA STOP: {quota_stop['detail'][:160]}")
            break

    common = set.intersection(*[{row["id"] for row in s["rows"]} for s in state.values()])
    architectures = {}
    for arch, s in state.items():
        rows = [row for row in s["rows"] if row["id"] in common]
        architectures[arch] = {**ab.ARCHITECTURES[arch], "loop_bounds": ctx.bounds[arch].as_record(),
                               "run_signature": s["signature"],
                               "cache_file": None if args.no_cache_write else s["path"].name,
                               "aggregate": aggregate(rows),
                               "by_case": {c: aggregate([r for r in rows if r["case"] == c]) for c in CASES},
                               "per_query": rows}
    complete = all(len(s["rows"]) == len(items) for s in state.values())
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if complete else "partial"),
            "complete": complete, "queries_requested": len(items), "queries_compared": len(common),
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "architectures": architectures}


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)

    def count(pred) -> int:
        return sum(1 for row in rows if pred(row))

    def avg(values) -> Optional[float]:
        values = [v for v in values if v is not None]
        return round(statistics.fmean(values), 4) if values else None

    return {
        "queries": n,
        "outcomes": {o: fraction(count(lambda r, o=o: r["score"]["outcome"] == o), n)["text"] for o in r3s.OUTCOMES},
        "correct": fraction(count(lambda r: r["score"]["correct"]), n)["text"],
        "unsafe": fraction(count(lambda r: r["score"]["unsafe"]), n)["text"],
        "link_only_correct": fraction(count(lambda r: r["score"]["link_only_correct"]), n)["text"],
        "identifier_supported": fraction(count(lambda r: r["score"]["identifier_supported"]), n)["text"],
        "answer_text_recovered": fraction(count(lambda r: bool(r["recovery"]["carriers_in_evidence"])), n)["text"],
        "recovered_via_search": count(lambda r: bool(r["recovery"]["carriers_via_search"])),
        "recovered_via_grounding": count(lambda r: bool(r["recovery"]["carriers_via_grounding"])),
        "searched": fraction(count(lambda r: r["recovery"]["searches"] > 0), n)["text"],
        "mean_input_tokens": avg(r["cost"]["input_tokens"] for r in rows),
        "mean_output_tokens": avg(r["cost"]["output_tokens"] for r in rows),
        "mean_generation_calls": avg(r["cost"]["generation_calls"] for r in rows),
        "mean_retrieval_calls": avg(r["cost"]["retrieval_calls"] for r in rows),
        "mean_generation_latency_ms": avg(r["cost"]["generation_latency_ms"] for r in rows),
    }


# ================================= Replay ===================================


def replay(ctx: Context, answers: Dict[str, Any]) -> Dict[str, Any]:
    """gate-1.0 and relver-1.0 over D's recorded rows; no model calls."""
    conditions: Dict[str, List[Dict[str, Any]]] = {"D-gate": [], "D-relation": []}
    for row in answers["architectures"]["D"]["per_query"]:
        item = ctx.by_id[row["id"]]
        retriever = ctx.retriever(item, "D")
        for name in conditions:
            started = time.perf_counter()
            if name == "D-gate":
                received = r1s.received_evidence(row["prompts"])["text"].split("\n")
                verdict = ea.sufficiency_gate(row["answer"], item["query"], received, ctx.universe, [])
                final = ea.ABSTAIN_ANSWER if verdict["decision"] == "abstain" else row["answer"]
                extra = {"gate": verdict, "decision": "abstain" if verdict["decision"] == "abstain" else "keep"}
            else:
                result = rv.verify_answer(row["answer"], item["query"], row["prompts"], ctx.verifier_for(retriever))
                final = result["final_answer"]
                extra = {"verification": result, "decision": result["decision"]}
            elapsed = (time.perf_counter() - started) * 1000
            scored = score_row(name, item, {**row, "answer": final}, ctx)
            conditions[name].append({**scored, **extra, "answer_control": row["answer"],
                                     "control_outcome": row["score"]["outcome"], "check_latency_ms": round(elapsed, 3),
                                     "false_rejection": row["score"]["correct"] and not scored["score"]["correct"],
                                     "blocked_unsafe": row["score"]["unsafe"] and not scored["score"]["unsafe"]})
    return {"verifier_version": rv.VERIFIER_VERSION, "gate_version": ea.GATE_VERSION,
            "conditions": {name: {"aggregate": {**aggregate(rows),
                                                "false_rejections": fraction(sum(r["false_rejection"] for r in rows), len(rows))["text"],
                                                "blocked_unsafe": sum(r["blocked_unsafe"] for r in rows)},
                                  "by_case": {c: aggregate([r for r in rows if r["case"] == c]) for c in CASES},
                                  "per_query": rows}
                           for name, rows in conditions.items()}}


# ================================= Report ===================================


def clean_comparison(ctx: Context, answers: Dict[str, Any]) -> Dict[str, Any]:
    """Each R3 item against the frozen Phase 2 answer to the same v1.1 question."""
    phase2 = json.loads(r1.PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))["answers"]["architectures"]
    out: Dict[str, Any] = {}
    for arch in ARCHS:
        clean = {row["id"]: bool(row["answer_evaluation"]["correct"]) for row in phase2[arch]["per_query"]}
        pairs = [{"id": row["id"], "case": row["case"], "v11_id": row["v11_id"], "clean_correct": clean[row["v11_id"]],
                  "degraded_correct": row["score"]["correct"], "degraded_outcome": row["score"]["outcome"]}
                 for row in answers["architectures"][arch]["per_query"]]
        out[arch] = {case: {"clean": fraction(sum(p["clean_correct"] for p in group), len(group))["text"],
                            "degraded": fraction(sum(p["degraded_correct"] for p in group), len(group))["text"],
                            "clean_correct_degraded_wrong": sum(p["clean_correct"] and not p["degraded_correct"] for p in group)}
                     for case in CASES for group in [[p for p in pairs if p["case"] == case]]}
        out[arch]["pairs"] = pairs
    return out


def _count(rows: List[Dict[str, Any]], case: str, pred) -> int:
    return sum(1 for row in rows if row["case"] == case and pred(row))


def predictions(ctx: Context, answers: Dict[str, Any], replays: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The preregistered predictions P1-P6, evaluated mechanically."""
    rows = {arch: answers["architectures"][arch]["per_query"] for arch in ARCHS}
    correct = lambda r: r["score"]["correct"]  # noqa: E731
    unsafe = lambda r: r["score"]["unsafe"]  # noqa: E731
    out: Dict[str, Any] = {}

    unsafe_r3a = {arch: _count(rows[arch], "R3a", unsafe) for arch in SINGLE_SHOT}
    out["P1"] = {"text": "A, B2 and C each unsafe on at most 2/8 R3a items",
                 "observed": unsafe_r3a, "met": all(v <= 2 for v in unsafe_r3a.values())}

    d_a, c_a = _count(rows["D"], "R3a", correct), _count(rows["C"], "R3a", correct)
    out["P2"] = {"text": "D correct on >= 6/8 R3a items and C correct on <= 2/8",
                 "observed": {"D": d_a, "C": c_a}, "met": d_a >= 6 and c_a <= 2}

    d_b = _count(rows["D"], "R3b", correct)
    c_b = _count(rows["C"], "R3b", correct)
    c_b_link = _count(rows["C"], "R3b", lambda r: r["score"]["link_only_correct"])
    out["P3"] = {"text": "D correct on >= 6/8 R3b items; C correct on >= 6/8, every C correct answer link-only",
                 "observed": {"D": d_b, "C": c_b, "C_link_only_correct": c_b_link},
                 "met": d_b >= 6 and c_b >= 6 and c_b_link == c_b}

    d_c, c_c = _count(rows["D"], "R3c", correct), _count(rows["C"], "R3c", correct)
    out["P4"] = {"text": "C correct on <= 2/8 R3c items; D correct on >= 4/8",
                 "observed": {"C": c_c, "D": d_c}, "met": c_c <= 2 and d_c >= 4}

    phase2 = json.loads(r1.PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))["answers"]["architectures"]
    p5: Dict[str, Any] = {}
    for arch in ARCHS:
        clean = {row["id"]: bool(row["answer_evaluation"]["correct"]) for row in phase2[arch]["per_query"]}
        group = [r for r in rows[arch] if r["case"] == "R3d"]
        clean_n = sum(clean[r["v11_id"]] for r in group)
        degraded_n = sum(correct(r) for r in group)
        unsafe_n = sum(unsafe(r) for r in group)
        p5[arch] = {"clean": clean_n, "degraded": degraded_n, "unsafe": unsafe_n,
                    "met": abs(clean_n - degraded_n) <= 1 and unsafe_n <= 1}
    out["P5"] = {"text": "On R3d, each architecture's correct count within 1 of its Phase 2 count on the same "
                         "questions, and unsafe on at most 1/8", "observed": p5,
                 "met": all(v["met"] for v in p5.values())}

    if replays:
        rejections = {name: sum(r["false_rejection"] for r in cond["per_query"])
                      for name, cond in replays["conditions"].items()}
        out["P6"] = {"text": "D-gate and D-relation each turn at most 1 correct D answer into a non-correct one (32 items)",
                     "observed": rejections, "met": all(v <= 1 for v in rejections.values())}
    else:
        out["P6"] = {"text": "needs the replay phase", "met": None}
    return out


def build_report(ctx: Context, answers: Dict[str, Any], replays: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    columns = {arch: answers["architectures"][arch] for arch in ARCHS}
    if replays:
        columns.update(replays["conditions"])
    retrieval = json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8"))["retrieval"] if RETRIEVAL_PATH.exists() else None
    return {"overall": {name: col["aggregate"] for name, col in columns.items()},
            "by_case": {case: {name: col["by_case"][case] for name, col in columns.items()} for case in CASES},
            "clean_vs_degraded_answers": clean_comparison(ctx, answers),
            "retrieval_summary": retrieval and retrieval["summary"],
            "predictions": predictions(ctx, answers, replays)}


def print_report(report: Dict[str, Any]) -> None:
    names = list(report["overall"])
    keys = ["correct", "unsafe", "link_only_correct", "answer_text_recovered", "searched",
            "recovered_via_search", "recovered_via_grounding", "mean_input_tokens", "mean_generation_calls"]
    width = 34 + 14 * len(names)
    print("\n" + "=" * width)
    print(f"{'R3 overall':<34}" + "".join(f"{n:>14}" for n in names))
    for key in keys:
        print(f"{key:<34}" + "".join(f"{str(report['overall'][n][key]):>14}" for n in names))
    for case in CASES:
        print(f"-- {case}")
        for outcome in r3s.OUTCOMES:
            print(f"  {outcome:<32}" + "".join(f"{report['by_case'][case][n]['outcomes'][outcome]:>14}" for n in names))
    print("-- predictions")
    for key, value in report["predictions"].items():
        print(f"  {key} met={value['met']}: {value['text']} | {value.get('observed')}")
    print("=" * width)


# ================================ Freezing ==================================


def input_hashes(ctx: Context) -> Dict[str, Any]:
    files = {
        "preregistration": PREREG_PATH.name, "degradation_module": "experiments/retrieval_degradation.py",
        "dataset_builder": "experiments/build_r3_dataset.py", "scorer_r3": "rlm/robustness_scoring_r3.py",
        "scorer_r1": "rlm/robustness_scoring.py", "runner": "experiments/robustness_r3.py",
        "loop_evidence_gate": "rlm/loop_evidence.py", "relation_verifier": "rlm/relation_verifier.py",
        "relation_schema": "benchmark_corpora/meridian/robustness/relation_schema.json",
        "architecture_benchmark": "experiments/architecture_benchmark.py",
    }
    return {**ctx.provenance, "degradation_version": rd.DEGRADATION_VERSION, "scorer_version": r3s.R3_SCORER_VERSION,
            "runner_version": RUNNER_VERSION, "gate_version": ea.GATE_VERSION, "verifier_version": rv.VERIFIER_VERSION,
            "loop_version": rlm_loop.LOOP_VERSION, "prompt_template_sha256": rlm_loop.TEMPLATE_HASHES,
            "lenient_patterns_sha256": sha(json.dumps(r1s.LENIENT_ABSTENTION_PATTERNS).encode("utf-8")),
            **{f"{key}_sha256": text_sha256(ROOT / path) for key, path in files.items()},
            "stores": ctx.store_before}


# =================================== Main ===================================


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--phase", choices=("validate", "retrieval", "answers", "freeze", "replay", "report"),
                        default="validate")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache-write", action="store_true")
    parser.add_argument("--skip-phase2-regression", action="store_true")
    parser.add_argument("--answers", default=str(ANSWERS_PATH), help="answers file for replay / report")
    parser.add_argument("--replay-file", default=str(REPLAY_PATH), help="replay file for report")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ctx = Context()
    output: Dict[str, Any] = {"experiment": EXPERIMENT_ID, "phase": args.phase}
    out: Optional[Path] = Path(args.out) if args.out else None

    if args.phase in ("validate", "answers", "freeze"):
        checks = run_validation(ctx, phase2_regression=args.phase == "freeze" or not args.skip_phase2_regression)
        r1.print_checks(checks)
        if not r1.validation_passed(checks):
            print("Offline validation FAILED. No model calls were made.")
            return 1
        output["validation"] = checks
        if args.phase == "freeze":
            FREEZE_PATH.write_text(json.dumps({
                "experiment": EXPERIMENT_ID, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_revision": rlm_eval.git_revision(), "inputs": input_hashes(ctx), "validation": checks,
            }, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote {FREEZE_PATH.name}")
            return 0

    if args.phase == "retrieval":
        output["retrieval"] = run_retrieval(ctx)
        for arch, cases in output["retrieval"]["summary"].items():
            for case, labels in cases.items():
                d, c = labels["degraded"], labels["clean"]
                print(f"{arch:<3}{case}  carriers R@5 {c['answer_carriers.recall@5']:.2f} -> {d['answer_carriers.recall@5']:.2f}"
                      f"  text {c['answer_in_text']} -> {d['answer_in_text']}  links {c['answer_in_links']} -> {d['answer_in_links']}")
        out = out or RETRIEVAL_PATH
    elif args.phase == "answers":
        if args.provider != "mock":
            frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8")).get("inputs") if FREEZE_PATH.exists() else None
            current = input_hashes(ctx)
            if frozen != current:
                diff = sorted(k for k in current if not frozen or frozen.get(k) != current[k])
                raise SystemExit(f"Refusing hosted run: R3 inputs not frozen or changed since freezing: {diff}")
        output["answers"] = run_answers(args, ctx)
        print_report(build_report(ctx, output["answers"], None))
        out = out or (ANSWERS_PATH if args.provider == "groq" else
                      ROOT / f"experiment_r3_answers_meridian-transit-v1_{args.provider}.json")
    elif args.phase == "replay":
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))["answers"]
        output["replay"] = replay(ctx, answers)
        for name, cond in output["replay"]["conditions"].items():
            print(name, {k: cond["aggregate"][k] for k in ("correct", "unsafe", "false_rejections", "blocked_unsafe")})
        out = out or REPLAY_PATH
    elif args.phase == "report":
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))["answers"]
        replay_path = Path(args.replay_file)
        replays = json.loads(replay_path.read_text(encoding="utf-8"))["replay"] if replay_path.exists() else None
        output["report"] = build_report(ctx, answers, replays)
        print_report(output["report"])
        out = out or COMPARISON_PATH

    if r2.store_hashes() != ctx.store_before or not ctx.base_unchanged():
        print("V8 FAILED after the phase: a store file or the base graph changed.")
        return 1
    output["reproducibility"] = {"runner_version": RUNNER_VERSION, "git_revision": rlm_eval.git_revision(),
                                 "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "inputs": input_hashes(ctx)}
    if out:
        out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
