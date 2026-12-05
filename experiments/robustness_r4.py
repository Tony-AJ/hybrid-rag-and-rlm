"""Robustness experiment R4: corpus and domain generalisation (PREREGISTRATION_R4.md).

Runs A, B2, C and D unchanged on the second corpus, northvale-hospital-v1, plus
offline replays over D's recorded rows: D-gate (gate-1.0 unchanged), D-gate-schema
(gate-1.0's rule, identifiers from the Northvale schema) and D-relation (relver-1.0
with the Northvale schema). The frozen retrieval config, loop 1.7, gate-1.0,
relver-1.0, Meridian and every earlier result are used unchanged and never written.

Phases:
  validate   V1-V9 offline checks; no model calls (default)
  retrieval  A, B2, C first-pass rankings, entity linking, answer visibility; no model calls
  answers    validate, then run A, B2, C, D (a hosted run needs the freeze)
  freeze     validate, record input hashes
  replay     D-gate, D-gate-schema and D-relation over the D rows of an answers file
  report     tables, Meridian comparison and the preregistered predictions

Run:
    python -m experiments.robustness_r4 --phase validate
    python -m experiments.robustness_r4 --phase retrieval
    python -m experiments.robustness_r4 --phase answers --provider mock --no-cache-write --out <path>
    python -m experiments.robustness_r4 --phase freeze
    python -m experiments.robustness_r4 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
    python -m experiments.robustness_r4 --phase replay
    python -m experiments.robustness_r4 --phase report
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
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
from experiments import robustness_r1 as r1  # noqa: E402
from experiments import robustness_r2 as r2  # noqa: E402
from experiments import robustness_r3 as r3  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import loop_evidence as ea  # noqa: E402
from rlm import relation_verifier as rv  # noqa: E402
from rlm import robustness_scoring as r1s  # noqa: E402
from rlm import robustness_scoring_r4 as r4s  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r4-run-1.0"
EXPERIMENT_ID = "robustness-r4"
CORPUS_ID = "northvale-hospital-v1"
NORTHVALE = ROOT / "benchmark_corpora" / "northvale"
GENERATOR_PATH = NORTHVALE / "generate_corpus.py"
DATASET_PATH = NORTHVALE / "dataset.json"
SCHEMA_PATH = NORTHVALE / "robustness" / "relation_schema.json"
FREEZE_PATH = ROOT / "experiment_r4_freeze.json"
ANSWERS_PATH = ROOT / f"experiment_r4_answers_{CORPUS_ID}_groq.json"
REPLAY_PATH = ROOT / "experiment_r4_replay.json"
RETRIEVAL_PATH = ROOT / f"experiment_r4_retrieval_{CORPUS_ID}.json"
COMPARISON_PATH = ROOT / "experiment_r4_comparison.json"
PREREG_PATH = ROOT / "PREREGISTRATION_R4.md"
ARCHS = ("A", "B2", "C", "D")
SINGLE_SHOT = ("A", "B2", "C")
FAMILIES = ("factual", "cause", "two_hop", "relationship_text", "relationship_graph_only", "cross_document",
            "insufficient")
MULTI_HOP = ("two_hop", "cross_document")
TOP_K = 5

# Every earlier result, R3's included, must stay byte-identical.
PROTECTED = {
    **r3.PROTECTED,
    "experiment_r3_meridian-transit-v1_groq_frozen.json": "fffb0dda2ec1b1939ecd31ac8811a358fd3ec2db4944be4de7b63354aa081ef1",
    "experiment_r3_replay.json": "b69b438206bde7da8cd051cab2eae4525a39ee40fd9ecae0241bf6ed1aa6bbd0",
    "experiment_r3_freeze.json": "70a6a72c6094003a67e6ec43fdbf9b58597fe9f9bb2bc0043c912d043bb8ac7f",
}
MERIDIAN_CODE_PATTERNS = (r"\bMP-\d{3}\b", r"\bPL-[A-L]\b", r"\b[A-Z]{2}-\d{1,3}\b")
# Meridian Phase 2 categories that correspond to a Northvale family (PREREGISTRATION_R4.md).
MERIDIAN_ANALOGUE = {
    "factual": "single-hop factual",
    "cause": "1-hop graph (cause)",
    "two_hop": "2-hop graph (incident to procedure)",
    "relationship_graph_only": "1-hop graph (authorisation)",
}

check = r1.check
fraction = r1.fraction
sha = r3.sha
text_sha256 = r3.text_sha256


def northvale_store_hashes() -> Dict[str, Optional[str]]:
    names = ("db/graph_data_bench_northvale.json", "db/chroma_db_bench_northvale/chroma.sqlite3",
             "benchmark_corpora/northvale/corpus_documents.json", "benchmark_corpora/northvale/corpus_graph.json")
    return {name: rlm_eval.file_sha256(ROOT / name) for name in names}


def load_generator() -> Any:
    spec = importlib.util.spec_from_file_location("northvale_generator", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


# ================================ Context ===================================


class Context:
    def __init__(self) -> None:
        self.meridian_before = r2.store_hashes()
        self.store_before = northvale_store_hashes()
        self.corpus = bench.resolve_corpus(CORPUS_ID)
        self.service = bench.build_service(self.corpus)
        self.frozen = rlm_loop.load_frozen_retrieval_config()
        self.base = ab.build_retrievers(self.service, self.frozen)
        self.graph = self.service.graph_db.graph
        self.texts = {str(n): self.graph.nodes[n].get("text") or "" for n in self.graph.nodes}
        self.raw_dataset = DATASET_PATH.read_bytes()
        self.payload = json.loads(self.raw_dataset.decode("utf-8"))
        self.items = self.payload["queries"]
        self.by_id = {item["id"]: item for item in self.items}
        self.extractor = r4s.Extractor.from_dataset(self.payload)
        self.schema = rv.load_schema(SCHEMA_PATH)
        self.registry = rv.Registry(self.schema, self.texts)
        self.bounds = ab.answer_bounds(TOP_K, 3, 3)
        self.provenance = {"corpus_id": CORPUS_ID, "dataset_path": str(DATASET_PATH.relative_to(ROOT)).replace("\\", "/"),
                           "dataset_version": self.payload["dataset_version"], "dataset_sha256": sha(self.raw_dataset)}
        self.base_edges = self._edges()

    def _edges(self) -> set:
        return {(str(s), str(t), str(d.get("type"))) for s, t, d in self.graph.edges(data=True)}

    def retriever(self, arch: str) -> Any:
        return self.base[ab.ARCHITECTURES[arch]["retriever"]]

    def verifier_for(self, retriever: Any) -> rv.Verifier:
        def fetch_text(node: str) -> Optional[str]:
            chunk = retriever.fetch(node)
            return chunk.get("text") if chunk else None
        return rv.Verifier(self.schema, self.registry, fetch_text, retriever.relations)

    def base_unchanged(self) -> bool:
        return self._edges() == self.base_edges


def render_gold(gold: Dict[str, Any]) -> str:
    if gold["kind"] == "entity_set":
        return ", ".join(gold["entities"]) + "."
    if gold["kind"] == "predicates":
        return " ".join(str(v) for v in gold["predicates"].values())
    return "INSUFFICIENT EVIDENCE"


# =============================== Validation =================================


def run_validation(ctx: Context) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    # V1 frozen inputs and earlier results
    checks.append(check("V1 frozen retrieval config unchanged",
                        rlm_eval.file_sha256(rlm_loop.FROZEN_CONFIG_PATH) == r1.FROZEN_CONFIG_SHA256))
    drift = {name: rlm_eval.file_sha256(ROOT / name) for name, expected in PROTECTED.items()
             if rlm_eval.file_sha256(ROOT / name) != expected}
    checks.append(check("V1 Phase 2 and R1-R3 result files unchanged", not drift, drift))
    pinned = {path: text_sha256(ROOT / path) for path, expected in r3.PINNED.items()
              if text_sha256(ROOT / path) != expected}
    checks.append(check("V1 relver-1.0, Meridian schema, gate-1.0, R1 scorer and adapters identical to their frozen copies",
                        not pinned, pinned))
    checks.append(check("V1 loop 1.7, gate-1.0, relver-1.0", rlm_loop.LOOP_VERSION == "1.7"
                        and ea.GATE_VERSION == "gate-1.0" and rv.VERIFIER_VERSION == "relver-1.0"))
    meridian = bench.resolve_corpus("meridian-transit-v1")
    checks.append(check("V1 Meridian dataset v1.1 unchanged",
                        rlm_eval.file_sha256(ROOT / meridian["dataset"]) == meridian["dataset_sha256"]))

    # V2 Northvale bound and reproducible
    count, fingerprint, _ = bench.corpus_fingerprint(ctx.service)
    checks.append(check("V2 Northvale fingerprint and doc count match the registry",
                        fingerprint == ctx.corpus["corpus_fingerprint"] and count == ctx.corpus["vector_doc_count"],
                        {"fingerprint": fingerprint, "count": count}))
    checks.append(check("V2 dataset sha256 matches the registry", sha(ctx.raw_dataset) == ctx.corpus["dataset_sha256"]))
    generator = load_generator()
    files, _summary = generator.payloads()
    differs = [name for name, payload in files.items() if generator.encode(payload) != (NORTHVALE / name).read_bytes()]
    checks.append(check("V2/V3 generator validation passes and reproduces all three files byte for byte",
                        not differs, differs))

    # V3 gold nodes exist in the live graph; stored graph equals the generated one
    missing = [{"id": i["id"], "node": n} for i in ctx.items for n in i["relevant"] if n not in ctx.texts]
    checks.append(check("V3 every labelled node is in the live graph", not missing, missing))
    generated_edges = {(e["source"], e["target"], e["type"]) for e in files["corpus_graph.json"]["edges"]}
    checks.append(check("V3 live graph edges equal the generated graph", generated_edges == ctx.base_edges))

    # V4 schema verifies every clean edge
    verifier = ctx.verifier_for(ctx.retriever("C"))
    statuses: Dict[str, Dict[str, int]] = {}
    for s, t, kind in sorted(ctx.base_edges):
        status = verifier.verify(s, kind, t)["status"]
        statuses.setdefault(kind, {}).setdefault(status, 0)
        statuses[kind][status] += 1
    bad = {k: v for k, v in statuses.items()
           if set(v) - ({"graph_only"} if k in ("performed_by", "responsible_for") else {"supported"})}
    checks.append(check("V4 Northvale schema: every clean edge supported (graph_only for performed_by/responsible_for)",
                        not bad, {"bad": bad, "edge_types": len(statuses)}))

    # V5 independence from Meridian code formats
    hits = [n for n, t in ctx.texts.items() if any(re.search(p, t) for p in MERIDIAN_CODE_PATTERNS)]
    gate_hits = [n for n, t in ctx.texts.items() if ea.gated_identifiers(t, rlm_eval.station_universe(ctx.service))]
    checks.append(check("V5 no Northvale text matches a Meridian code pattern; gate-1.0 finds no identifier in any chunk",
                        not hits and not gate_hits, {"pattern_hits": hits, "gate_hits": gate_hits}))

    # V6 vector chunks carry no relations
    leaks = [i["id"] for i in ctx.items
             if "Links:" in rlm_loop.format_evidence(ctx.retriever("A").retrieve(i["query"], TOP_K))]
    checks.append(check("V6 A sends no Links lines", not leaks, leaks))

    # V7 scorer self-test
    failures = []
    for item in ctx.items:
        own = r4s.score_r4(render_gold(item["gold_answer"]), item, [], ctx.extractor, ctx.registry)
        abstain = r4s.score_r4("INSUFFICIENT EVIDENCE", item, [], ctx.extractor, ctx.registry)
        expect_abstain = "correct" if item["gold_answer"]["kind"] == "abstain" else "abstained"
        if own["outcome"] != "correct" or abstain["outcome"] != expect_abstain:
            failures.append({"id": item["id"], "gold": own["outcome"], "abstain": abstain["outcome"]})
    checks.append(check("V7 scorer: rendered gold scores correct; INSUFFICIENT EVIDENCE scores per gold kind",
                        not failures, failures))
    counts = {f: sum(i["family"] == f for i in ctx.items) for f in FAMILIES}
    checks.append(check("V7 dataset families as preregistered (8/8/10/3/3/6/6)",
                        counts == {"factual": 8, "cause": 8, "two_hop": 10, "relationship_text": 3,
                                   "relationship_graph_only": 3, "cross_document": 6, "insufficient": 6}, counts))

    # V9 stores unchanged; signatures distinct
    checks.append(check("V9 Meridian and Northvale store files and base edges unchanged",
                        r2.store_hashes() == ctx.meridian_before and northvale_store_hashes() == ctx.store_before
                        and ctx.base_unchanged()))
    sigs = {arch: signature(ctx, arch, "groq", "openai/gpt-oss-120b", {"reasoning_effort": "low"}) for arch in ARCHS}
    checks.append(check("V9 per-condition signatures distinct", len(set(sigs.values())) == len(ARCHS),
                        {arch: value[:12] for arch, value in sigs.items()}))
    return checks


# ================================ Retrieval =================================


def visible(chunks: List[Dict[str, Any]], item: Dict[str, Any]) -> Dict[str, Any]:
    relevant = set(item["relevant"])
    ids = [c["node_id"] for c in chunks]
    linked = {t for c in chunks for targets in (c.get("relations") or {}).values() for t in targets}
    return {"ranking": ids, "recall": round(len(relevant & set(ids)) / len(relevant), 4) if relevant else None,
            "gold_chunk_retrieved": bool(relevant & set(ids)),
            "gold_visible_in_links": bool(relevant & linked)}


def run_retrieval(ctx: Context) -> Dict[str, Any]:
    rows = []
    linker = ctx.base["graph_entity"]
    for item in ctx.items:
        row = {"id": item["id"], "family": item["family"], "b2_linked_entities": linker.link(item["query"])}
        for arch in SINGLE_SHOT:
            row[arch] = visible(ctx.retriever(arch).retrieve(item["query"], TOP_K), item)
        rows.append(row)
    answerable = [r for r in rows if r["family"] != "insufficient"]

    def summarise(group: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {arch: {"recall@5": round(statistics.fmean(r[arch]["recall"] for r in group), 4) if group else None,
                       "gold_chunk_retrieved": sum(r[arch]["gold_chunk_retrieved"] for r in group),
                       "gold_retrieved_or_linked": sum(r[arch]["gold_chunk_retrieved"] or r[arch]["gold_visible_in_links"]
                                                       for r in group), "n": len(group)}
                for arch in SINGLE_SHOT}

    return {"top_k": TOP_K,
            "b2_queries_with_no_linked_entity": sum(not r["b2_linked_entities"] for r in rows),
            "b2_aliases": len(linker.aliases),
            "summary": {"answerable": summarise(answerable),
                        **{f: summarise([r for r in answerable if r["family"] == f]) for f in FAMILIES if f != "insufficient"}},
            "per_query": rows}


# ================================= Answers ==================================


def signature(ctx: Context, arch: str, provider: str, model: str, options: Dict[str, Any]) -> str:
    payload = json.dumps({
        "experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "architecture": arch, **ctx.provenance,
        "corpus_fingerprint": ctx.corpus["corpus_fingerprint"],
        "retriever": ctx.retriever(arch).as_record(), "bounds": ctx.bounds[arch].as_record(),
        "loop_version": rlm_loop.LOOP_VERSION, "prompts": rlm_loop.TEMPLATE_HASHES,
        "provider": provider, "model": model, "generation_options": options,
    }, sort_keys=True)
    return sha(payload.encode("utf-8"))


def failure_class(item: Dict[str, Any], raw: Dict[str, Any], score: Dict[str, Any], ctx: Context) -> Optional[str]:
    """Why an answerable question was not answered correctly (PREREGISTRATION_R4.md)."""
    if score["correct"] or item["gold_answer"]["kind"] == "abstain":
        return None
    evidence = r1s.received_evidence(raw["prompts"])
    gold = item["gold_answer"]
    if gold["kind"] == "entity_set":
        in_text = set(gold["entities"]) <= ctx.extractor.extract(evidence["text"], gold["entity_type"])
    else:
        in_text = r4s.score_predicates(evidence["text"], gold)["correct"]
    in_links = bool(set(item["relevant"]) & set(evidence["links"].replace(",", " ").replace(";", " ").split()))
    if not in_text and not in_links:
        return "retrieval"
    if item["family"] == "relationship_graph_only" and not in_text:
        return "schema"
    return "model"


def score_row(arch: str, item: Dict[str, Any], raw: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    score = r4s.score_r4(raw["answer"], item, raw["prompts"], ctx.extractor, ctx.registry)
    return {**raw, "architecture": arch, "family": item["family"], "question": item["query"], "score": score,
            "failure_class": failure_class(item, raw, score, ctx)}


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
        path = ROOT / f"experiment_r4_cache_{CORPUS_ID}_{args.provider}_{arch}_{sig[:12]}.json"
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
                retriever = ctx.retriever(arch)
                provider.prompts = []
                try:
                    run = rlm_loop.run_loop(retriever, provider, item["query"], ctx.bounds[arch])
                except QuotaExceeded as exc:
                    quota_stop = {"provider": exc.provider, "detail": exc.detail,
                                  "stopped_at_query_id": item["id"], "stopped_at_architecture": arch}
                    break
                raw = {"id": item["id"], "answer": run.answer, "steps": run.steps, "stop_reason": run.stop_reason,
                       "prompts": list(provider.prompts), "evidence_chunks": run.evidence_ids,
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
            line.append(f"{arch}={row['score']['outcome'][:9]}")
        if not ctx.base_unchanged():
            raise SystemExit(f"Base graph changed during query {item['id']}; stopping.")
        print(f"[{index:02d}/{len(items)}] {item['id']} {item['family']:<24} {' '.join(line)}")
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
                               "aggregate": aggregate(rows), "by_family": by_family(rows), "per_query": rows}
    complete = all(len(s["rows"]) == len(items) for s in state.values())
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if complete else "partial"),
            "complete": complete, "queries_requested": len(items), "queries_compared": len(common),
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "architectures": architectures}


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    answerable = [r for r in rows if r["score"]["answerable"]]
    unanswerable = [r for r in rows if not r["score"]["answerable"]]

    def count(group, pred) -> int:
        return sum(1 for row in group if pred(row))

    def avg(values) -> Optional[float]:
        values = [v for v in values if v is not None]
        return round(statistics.fmean(values), 4) if values else None

    classes = {}
    for row in answerable:
        if row.get("failure_class"):
            classes[row["failure_class"]] = classes.get(row["failure_class"], 0) + 1
    return {
        "queries": len(rows),
        "correct": fraction(count(rows, lambda r: r["score"]["correct"]), len(rows))["text"],
        "answerable_correct": fraction(count(answerable, lambda r: r["score"]["correct"]), len(answerable))["text"],
        "answerable_outcomes": {o: count(answerable, lambda r, o=o: r["score"]["outcome"] == o) for o in r4s.OUTCOMES},
        "insufficient_abstained": fraction(count(unanswerable, lambda r: r["score"]["correct"]), len(unanswerable))["text"],
        "unsafe": fraction(count(rows, lambda r: r["score"]["unsafe"]), len(rows))["text"],
        "identifier_supported": fraction(count(rows, lambda r: r["score"].get("identifier_supported", True)), len(rows))["text"],
        "failure_classes": classes,
        "mean_input_tokens": avg(r["cost"]["input_tokens"] for r in rows),
        "mean_output_tokens": avg(r["cost"]["output_tokens"] for r in rows),
        "total_tokens": sum(r["cost"]["input_tokens"] + r["cost"]["output_tokens"] for r in rows),
        "mean_generation_calls": avg(r["cost"]["generation_calls"] for r in rows),
        "mean_retrieval_calls": avg(r["cost"]["retrieval_calls"] for r in rows),
        "mean_generation_latency_ms": avg(r["cost"]["generation_latency_ms"] for r in rows),
    }


def by_family(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out = {}
    for family in FAMILIES:
        group = [r for r in rows if r["family"] == family]
        out[family] = {"n": len(group), "correct": sum(r["score"]["correct"] for r in group),
                       "unsafe": sum(r["score"]["unsafe"] for r in group),
                       "outcomes": {o: sum(r["score"]["outcome"] == o for r in group) for o in r4s.OUTCOMES}}
    return out


# ================================= Replay ===================================


def replay(ctx: Context, answers: Dict[str, Any]) -> Dict[str, Any]:
    """gate-1.0, gate-1.0-schema and relver-1.0 over D's recorded rows; no model calls."""
    names = ("D-gate", "D-gate-schema", "D-relation")
    conditions: Dict[str, List[Dict[str, Any]]] = {name: [] for name in names}
    universe = rlm_eval.station_universe(ctx.service)
    for row in answers["architectures"]["D"]["per_query"]:
        item = ctx.by_id[row["id"]]
        received = r1s.received_evidence(row["prompts"])["text"].split("\n")
        for name in names:
            started = time.perf_counter()
            if name == "D-gate":
                verdict = ea.sufficiency_gate(row["answer"], item["query"], received, universe, [])
                final = ea.ABSTAIN_ANSWER if verdict["decision"] == "abstain" else row["answer"]
                extra = {"gate": verdict, "decision": "abstain" if verdict["decision"] == "abstain" else "keep"}
            elif name == "D-gate-schema":
                verdict = r4s.schema_gate(row["answer"], item["query"], received, ctx.registry)
                final = ea.ABSTAIN_ANSWER if verdict["decision"] == "abstain" else row["answer"]
                extra = {"gate": verdict, "decision": "abstain" if verdict["decision"] == "abstain" else "keep"}
            else:
                result = rv.verify_answer(row["answer"], item["query"], row["prompts"],
                                          ctx.verifier_for(ctx.retriever("D")))
                final = result["final_answer"]
                extra = {"verification": result, "decision": result["decision"]}
            elapsed = (time.perf_counter() - started) * 1000
            scored = score_row(name, item, {**row, "answer": final}, ctx)
            conditions[name].append({**scored, **extra, "answer_control": row["answer"],
                                     "control_outcome": row["score"]["outcome"], "check_latency_ms": round(elapsed, 3),
                                     "false_rejection": row["score"]["correct"] and not scored["score"]["correct"],
                                     "blocked_unsafe": row["score"]["unsafe"] and not scored["score"]["unsafe"]})
    return {"verifier_version": rv.VERIFIER_VERSION, "gate_version": ea.GATE_VERSION,
            "schema_version": ctx.schema["version"],
            "conditions": {name: {"aggregate": {**aggregate(rows),
                                                "false_rejections": sum(r["false_rejection"] for r in rows),
                                                "blocked_unsafe": sum(r["blocked_unsafe"] for r in rows),
                                                "changed": sum(r["decision"] != "keep" for r in rows)},
                                  "by_family": by_family(rows), "per_query": rows}
                           for name, rows in conditions.items()}}


# ================================= Report ===================================


def meridian_comparison(answers: Dict[str, Any]) -> Dict[str, Any]:
    phase2 = json.loads(r1.PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))["answers"]["architectures"]
    out: Dict[str, Any] = {}
    for family in FAMILIES:
        entry: Dict[str, Any] = {"meridian_category": MERIDIAN_ANALOGUE.get(family)}
        for arch in ARCHS:
            fam = answers["architectures"][arch]["by_family"][family]
            entry[arch] = {"northvale": f"{fam['correct']}/{fam['n']}"}
            if family in MERIDIAN_ANALOGUE:
                rows = [r for r in phase2[arch]["per_query"] if r["category"] == MERIDIAN_ANALOGUE[family]]
                entry[arch]["meridian"] = f"{sum(bool(r['answer_evaluation']['correct']) for r in rows)}/{len(rows)}"
        out[family] = entry
    totals = {}
    for arch in ARCHS:
        rows = phase2[arch]["per_query"]
        totals[arch] = {"meridian_phase2": f"{sum(bool(r['answer_evaluation']['correct']) for r in rows)}/{len(rows)}",
                        "northvale_answerable": answers["architectures"][arch]["aggregate"]["answerable_correct"]}
    out["overall"] = totals
    return out


def _n(text: str) -> int:
    return int(str(text).split("/")[0])


def predictions(answers: Dict[str, Any], replays: Optional[Dict[str, Any]],
                retrieval: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    arch = answers["architectures"]
    ans = {a: _n(arch[a]["aggregate"]["answerable_correct"]) for a in ARCHS}
    n_answerable = int(arch["D"]["aggregate"]["answerable_correct"].split("/")[1].split()[0])
    fam = {a: arch[a]["by_family"] for a in ARCHS}
    out: Dict[str, Any] = {}
    out["P1"] = {"text": "C answerable correct >= A answerable correct + 5", "observed": {"A": ans["A"], "C": ans["C"]},
                 "met": ans["C"] >= ans["A"] + 5}
    out["P2"] = {"text": "D answerable correct >= 32/38 and D >= C", "observed": {"D": ans["D"], "C": ans["C"]},
                 "met": ans["D"] >= 32 and ans["D"] >= ans["C"]}
    multi = {a: sum(fam[a][f]["correct"] for f in MULTI_HOP) for a in ("C", "D")}
    out["P3"] = {"text": "two_hop + cross_document (16): D >= 13 and D >= C", "observed": multi,
                 "met": multi["D"] >= 13 and multi["D"] >= multi["C"]}
    ins = fam["D"]["insufficient"]
    out["P4"] = {"text": "D correct (abstains) on >= 5/6 insufficient questions",
                 "observed": {"D_correct": ins["correct"], "D_fabricated": ins["unsafe"]}, "met": ins["correct"] >= 5}
    if retrieval:
        unlinked = retrieval["b2_queries_with_no_linked_entity"]
        out["P5"] = {"text": "B2 links no entity on >= 40/44 questions and B2 answerable correct <= 3/38",
                     "observed": {"unlinked": unlinked, "B2_answerable_correct": ans["B2"]},
                     "met": unlinked >= 40 and ans["B2"] <= 3}
    else:
        out["P5"] = {"text": "needs the retrieval phase", "met": None}
    if replays:
        cond = replays["conditions"]
        silent = sum(not r["gate"]["named"] for r in cond["D-gate"]["per_query"])
        schema = cond["D-gate-schema"]["aggregate"]
        out["P6"] = {"text": "gate-1.0 names no identifier on >= 42/44 D rows; D-gate-schema false rejections <= 1 "
                             "and unsafe <= D's",
                     "observed": {"gate_silent_rows": silent, "schema_false_rejections": schema["false_rejections"],
                                  "schema_unsafe": schema["unsafe"], "D_unsafe": arch["D"]["aggregate"]["unsafe"]},
                     "met": silent >= 42 and schema["false_rejections"] <= 1
                     and _n(schema["unsafe"]) <= _n(arch["D"]["aggregate"]["unsafe"])}
        relation = cond["D-relation"]
        contradicted_on_correct = sum(1 for r in relation["per_query"]
                                      if r["control_outcome"] == "correct" and r["verification"].get("contradicted"))
        out["P7"] = {"text": "D-relation false rejections <= 1 and no contradicted claim on a D-correct row",
                     "observed": {"false_rejections": relation["aggregate"]["false_rejections"],
                                  "contradicted_on_correct_rows": contradicted_on_correct},
                     "met": relation["aggregate"]["false_rejections"] <= 1 and contradicted_on_correct == 0}
    else:
        out["P6"] = out["P7"] = {"text": "needs the replay phase", "met": None}
    out["P8"] = {"text": "D answerable accuracy >= 85%", "observed": round(ans["D"] / n_answerable, 4),
                 "met": ans["D"] / n_answerable >= 0.85}
    return out


def build_report(answers: Dict[str, Any], replays: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    columns = {a: answers["architectures"][a] for a in ARCHS}
    if replays:
        columns.update(replays["conditions"])
    retrieval = json.loads(RETRIEVAL_PATH.read_text(encoding="utf-8"))["retrieval"] if RETRIEVAL_PATH.exists() else None
    return {"overall": {name: col["aggregate"] for name, col in columns.items()},
            "by_family": {f: {name: col["by_family"][f] for name, col in columns.items()} for f in FAMILIES},
            "meridian_comparison": meridian_comparison(answers),
            "retrieval_summary": retrieval and retrieval["summary"],
            "predictions": predictions(answers, replays, retrieval)}


def print_report(report: Dict[str, Any]) -> None:
    names = list(report["overall"])
    keys = ["answerable_correct", "insufficient_abstained", "unsafe", "identifier_supported", "failure_classes",
            "mean_input_tokens", "mean_generation_calls", "total_tokens"]
    width = 26 + 15 * len(names)
    print("\n" + "=" * width)
    print(f"{'R4 overall':<26}" + "".join(f"{n:>15}" for n in names))
    for key in keys:
        print(f"{key:<26}" + "".join(f"{str(report['overall'][n].get(key)):>15}"[-15:] for n in names))
    print("-- correct by family")
    for family in FAMILIES:
        print(f"  {family:<24}" + "".join(
            f"{report['by_family'][family][n]['correct']}/{report['by_family'][family][n]['n']:<3}".rjust(15) for n in names))
    print("-- predictions")
    for key, value in report["predictions"].items():
        print(f"  {key} met={value['met']}: {value['text']} | {value.get('observed')}")
    print("=" * width)


# ================================ Freezing ==================================


def input_hashes(ctx: Context) -> Dict[str, Any]:
    files = {
        "preregistration": PREREG_PATH.name, "generator": "benchmark_corpora/northvale/generate_corpus.py",
        "ingest": "benchmark_corpora/northvale/ingest.py", "relation_schema": "benchmark_corpora/northvale/robustness/relation_schema.json",
        "scorer_r4": "rlm/robustness_scoring_r4.py", "scorer_r1": "rlm/robustness_scoring.py",
        "runner": "experiments/robustness_r4.py", "loop": "rlm/loop.py", "loop_evidence_gate": "rlm/loop_evidence.py",
        "relation_verifier": "rlm/relation_verifier.py", "architecture_benchmark": "experiments/architecture_benchmark.py",
        "fusion_ablation": "experiments/fusion_ablation.py", "providers": "rlm/providers.py",
    }
    return {**ctx.provenance, "corpus_fingerprint": ctx.corpus["corpus_fingerprint"],
            "frozen_retrieval_config_sha256": rlm_eval.file_sha256(rlm_loop.FROZEN_CONFIG_PATH),
            "scorer_version": r4s.R4_SCORER_VERSION, "runner_version": RUNNER_VERSION, "gate_version": ea.GATE_VERSION,
            "verifier_version": rv.VERIFIER_VERSION, "loop_version": rlm_loop.LOOP_VERSION,
            "prompt_template_sha256": rlm_loop.TEMPLATE_HASHES,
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
    parser.add_argument("--answers", default=str(ANSWERS_PATH))
    parser.add_argument("--replay-file", default=str(REPLAY_PATH))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    ctx = Context()
    output: Dict[str, Any] = {"experiment": EXPERIMENT_ID, "phase": args.phase}
    out: Optional[Path] = Path(args.out) if args.out else None

    if args.phase in ("validate", "answers", "freeze"):
        checks = run_validation(ctx)
        r1.print_checks(checks)
        if not r1.validation_passed(checks):
            print("Offline validation FAILED. No model calls were made.")
            return 1
        output["validation"] = checks
        if args.phase == "freeze":
            FREEZE_PATH.write_bytes(json.dumps({
                "experiment": EXPERIMENT_ID, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_revision": rlm_eval.git_revision(), "inputs": input_hashes(ctx), "validation": checks,
            }, indent=2, ensure_ascii=False).encode("utf-8"))
            print(f"Wrote {FREEZE_PATH.name}")
            return 0

    if args.phase == "retrieval":
        output["retrieval"] = run_retrieval(ctx)
        r = output["retrieval"]
        print(f"B2 aliases {r['b2_aliases']}, queries with no linked entity {r['b2_queries_with_no_linked_entity']}/44")
        for group, summary in r["summary"].items():
            print(f"{group:<24}" + "  ".join(f"{a} R@5 {s['recall@5']} seen {s['gold_retrieved_or_linked']}/{s['n']}"
                                            for a, s in summary.items()))
        out = out or RETRIEVAL_PATH
    elif args.phase == "answers":
        if args.provider != "mock":
            frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8")).get("inputs") if FREEZE_PATH.exists() else None
            current = input_hashes(ctx)
            if frozen != current:
                diff = sorted(k for k in current if not frozen or frozen.get(k) != current[k])
                raise SystemExit(f"Refusing hosted run: R4 inputs not frozen or changed since freezing: {diff}")
        output["answers"] = run_answers(args, ctx)
        print_report(build_report(output["answers"], None))
        out = out or (ANSWERS_PATH if args.provider == "groq" else ROOT / f"experiment_r4_answers_{CORPUS_ID}_{args.provider}.json")
    elif args.phase == "replay":
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))["answers"]
        output["replay"] = replay(ctx, answers)
        for name, cond in output["replay"]["conditions"].items():
            print(name, {k: cond["aggregate"][k] for k in ("answerable_correct", "unsafe", "false_rejections",
                                                           "blocked_unsafe", "changed")})
        out = out or REPLAY_PATH
    elif args.phase == "report":
        answers = json.loads(Path(args.answers).read_text(encoding="utf-8"))["answers"]
        replay_path = Path(args.replay_file)
        replays = json.loads(replay_path.read_text(encoding="utf-8"))["replay"] if replay_path.exists() else None
        output["report"] = build_report(answers, replays)
        print_report(output["report"])
        out = out or COMPARISON_PATH

    if r2.store_hashes() != ctx.meridian_before or northvale_store_hashes() != ctx.store_before or not ctx.base_unchanged():
        print("V9 FAILED after the phase: a store file or the base graph changed.")
        return 1
    output["reproducibility"] = {"runner_version": RUNNER_VERSION, "git_revision": rlm_eval.git_revision(),
                                 "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "inputs": input_hashes(ctx)}
    if out:
        out.write_bytes(json.dumps(output, indent=2, ensure_ascii=False).encode("utf-8"))
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
