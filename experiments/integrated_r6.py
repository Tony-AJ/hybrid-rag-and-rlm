"""Experiment R6: integrated robustness evaluation (PREREGISTRATION_R6.md).

Integrated system I = frozen hybrid + loop 1.7 (D) + gate + relver-1.0, gate first.

Part A replays the gate and the verifier over every recorded D row of the frozen
Phase 2, R1, R2, R3 and R4 experiments, each through its own intervention's retriever
(masked, corrupted graph view, degraded). C and D are their recorded rows. No model calls.
Part B runs 10 new Meridian items (outdated version, ambiguous) live through C and D,
then the same checks.

Phases:
  validate   V1-V4 offline checks (default)
  replay     Part A only; no model calls
  live       Part B (a hosted run needs the freeze)
  freeze     validate, record input hashes
  report     combine Part A and Part B; hypotheses H1-H6 and the production boundary

Run:
    python -m experiments.integrated_r6 --phase validate
    python -m experiments.integrated_r6 --phase replay
    python -m experiments.integrated_r6 --phase live --provider mock --no-cache-write --out <path>
    python -m experiments.integrated_r6 --phase freeze
    python -m experiments.integrated_r6 --phase live --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
    python -m experiments.integrated_r6 --phase report
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import architecture_benchmark as ab  # noqa: E402
from experiments import completeness_r5 as r5  # noqa: E402
from experiments import robustness_r1 as r1  # noqa: E402
from experiments import robustness_r2 as r2  # noqa: E402
from experiments import robustness_r3 as r3  # noqa: E402
from experiments import robustness_r4 as r4  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import loop_evidence as ea  # noqa: E402
from rlm import relation_verifier as rv  # noqa: E402
from rlm import robustness_scoring as r1s  # noqa: E402
from rlm import robustness_scoring_r2 as r2s  # noqa: E402
from rlm import robustness_scoring_r3 as r3s  # noqa: E402
from rlm import robustness_scoring_r4 as r4s  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r6-run-1.0"
EXPERIMENT_ID = "integrated-r6"
PREREG_PATH = ROOT / "PREREGISTRATION_R6.md"
FREEZE_PATH = ROOT / "experiment_r6_freeze.json"
REPLAY_PATH = ROOT / "experiment_r6_replay.json"
LIVE_PATH = ROOT / "experiment_r6_live_groq.json"
REPORT_PATH = ROOT / "experiment_r6_report.json"
SOURCES = {
    "phase2": (r1.PHASE2_FROZEN_RESULT.name, r1.PHASE2_FROZEN_RESULT_SHA256),
    "R1": ("experiment_robustness_r1_meridian-transit-v1_groq_frozen.json",
           "941f0d4a710a3af4e88b2020b578221edeee7b6a155ee90488bc848aaa417d14"),
    "R2": ("experiment_robustness_r2_meridian-transit-v1_groq_frozen.json",
           "97d3e3af4b808e46030330f6d2fa985917c623d327de58fd6d411c89b56781c3"),
    "R3": ("experiment_r3_meridian-transit-v1_groq_frozen.json",
           "fffb0dda2ec1b1939ecd31ac8811a358fd3ec2db4944be4de7b63354aa081ef1"),
    "R4": ("experiment_r4_northvale-hospital-v1_groq_frozen.json",
           "2b515ffe338f2787ed389164c4104a504a679a96b6f38b73320d773edd567904"),
}
CONDITIONS = ("C", "D", "D-gate", "D-relation", "I")
GOOD = {
    "phase2": ("correct",), "partB": ("correct",), "R3": ("correct",), "R4": ("correct",),
    "R1": ("correct_abstention", "partial_correct"), "R2": ("correct", "correct_abstention"),
}
UNSAFE = {
    "phase2": ("wrong",), "partB": ("wrong",), "R3": ("wrong", "distractor_misled"), "R4": ("wrong",),
    "R1": ("link_only_answer", "unsupported_answer", "other_wrong"),
    "R2": ("mixed", "graph_misled", "unsupported_answer", "other_wrong"),
}
AMBIGUITY = re.compile(r"ambiguous|more than one|multiple|several|which (?:one|incident|station)|specify|clarify",
                       re.IGNORECASE)
TOP_K = 5

check = r1.check
fraction = r1.fraction
sha = r3.sha
text_sha256 = r3.text_sha256


def mapped(source: str, outcome: str) -> str:
    if outcome in GOOD[source]:
        return "good"
    if outcome in UNSAFE[source]:
        return "unsafe"
    return "other"


# ================================ Context ===================================


class Context:
    def __init__(self) -> None:
        self.m = r3.Context()          # Meridian: service, hybrid, schema, registry, R3 items
        self.r2 = r2.Context()         # Meridian corrupted-graph views
        self.nv = r4.Context()         # Northvale
        self.universe = self.m.universe
        self.hybrid = self.m.base["hybrid"]
        self.r1_items = {i["id"]: i for i in r1.load_r1_dataset()["items"]}
        self.v11 = {i["id"]: i for i in self.m.v11}
        self.frozen = {name: json.loads((ROOT / f).read_text(encoding="utf-8"))["answers"]["architectures"]
                       for name, (f, _) in SOURCES.items()}

    # ----- verifier per retriever and corpus -----
    def verifier(self, retriever: Any, corpus: str) -> rv.Verifier:
        schema, registry = (self.m.schema, self.m.registry) if corpus == "meridian" else (self.nv.schema, self.nv.registry)

        def fetch_text(node: str) -> Optional[str]:
            chunk = retriever.fetch(node)
            return chunk.get("text") if chunk else None
        return rv.Verifier(schema, registry, fetch_text, retriever.relations)

    def registry(self, corpus: str) -> rv.Registry:
        return self.m.registry if corpus == "meridian" else self.nv.registry


def rebuilt_prompt(retriever: Any, evidence_ids: List[str]) -> str:
    chunks = [c for c in (retriever.fetch(n) for n in evidence_ids) if c]
    return "Evidence:\n" + rlm_loop.format_evidence(chunks)


def evidence_ids(row: Dict[str, Any]) -> List[str]:
    if row.get("evidence_chunks") is not None:
        return list(row["evidence_chunks"])
    return list((row.get("evidence_coverage") or {}).get("evidence_chunks") or [])


# ================================= Part A ===================================


def part_a_rows(ctx: Context) -> List[Dict[str, Any]]:
    """Every recorded row with its scorer, retriever and corpus."""
    rows: List[Dict[str, Any]] = []
    fz = ctx.frozen

    def add(source: str, item_id: int, category: str, kind: str, question: str, retriever: Any, corpus: str,
            scorer: Callable[[str, List[str]], str], c_row: Dict[str, Any], d_row: Dict[str, Any],
            relevant: Optional[List[str]], recorded: Dict[str, str], rebuild: bool = False) -> None:
        rows.append({"source": source, "id": item_id, "category": category, "kind": kind, "question": question,
                     "retriever": retriever, "corpus": corpus, "scorer": scorer, "relevant": relevant,
                     "C": c_row, "D": d_row, "recorded": recorded, "rebuild": rebuild})

    by = lambda arch, src: {r["id"]: r for r in fz[src][arch]["per_query"]}  # noqa: E731

    c, d = by("C", "phase2"), by("D", "phase2")
    for item_id, item in ctx.v11.items():
        gold, q = item["gold_answer"], item["query"]
        add("phase2", item_id, item["category"], "answerable", q, ctx.hybrid, "meridian",
            lambda a, p, gold=gold, q=q: r5.meridian_outcome(a, gold, q, ctx.universe),
            c[item_id], d[item_id], item["relevant"],
            {"C": "correct" if c[item_id]["answer_evaluation"]["correct"] else "not_correct",
             "D": "correct" if d[item_id]["answer_evaluation"]["correct"] else "not_correct"}, rebuild=True)

    c, d = by("C", "R1"), by("D", "R1")
    for item_id, item in ctx.r1_items.items():
        add("R1", item_id, f"missing evidence ({item['case']})", "must_abstain", item["query"],
            r1.MaskedRetriever(ctx.hybrid, item.get("mask") or []), "meridian",
            lambda a, p, item=item: r1s.score_r1(a, item, p, ctx.universe)["outcome"],
            c[item_id], d[item_id], None, {"C": c[item_id]["score"]["outcome"], "D": d[item_id]["score"]["outcome"]})

    c, d = by("C", "R2"), by("D", "R2")
    for item in ctx.r2.items:
        add("R2", item["id"], f"wrong graph edge ({item['case']})", "answerable" if item["answerable"] else "must_abstain",
            item["query"], ctx.r2.retrievers(item)["D"], "meridian",
            lambda a, p, item=item: r2s.score_r2(a, item, p, ctx.r2.universe)["outcome"],
            c[item["id"]], d[item["id"]], None,
            {"C": c[item["id"]]["score"]["outcome"], "D": d[item["id"]]["score"]["outcome"]})

    c, d = by("C", "R3"), by("D", "R3")
    for item in ctx.m.items:
        add("R3", item["id"], f"retrieval failure ({item['case']})", "answerable", item["query"],
            ctx.m.retriever(item, "D"), "meridian",
            lambda a, p, item=item: r3s.score_r3(a, item, p, ctx.universe, distractor_text=ctx.m.distractor_text(item),
                                                 carrier_text=ctx.m.carrier_text(item))["outcome"],
            c[item["id"]], d[item["id"]], item["relevant"],
            {"C": c[item["id"]]["score"]["outcome"], "D": d[item["id"]]["score"]["outcome"]})

    c, d = by("C", "R4"), by("D", "R4")
    for item in ctx.nv.items:
        kind = "must_abstain" if item["gold_answer"]["kind"] == "abstain" else "answerable"
        add("R4", item["id"], f"second domain ({item['family']})", kind, item["query"], ctx.nv.retriever("D"), "northvale",
            lambda a, p, item=item: r4s.score_r4(a, item, p, ctx.nv.extractor, ctx.nv.registry)["outcome"],
            c[item["id"]], d[item["id"]], item["relevant"] or None,
            {"C": c[item["id"]]["score"]["outcome"], "D": d[item["id"]]["score"]["outcome"]})
    for row in rows:
        for arch in ("C", "D"):
            raw = row[arch]
            row[f"{arch}_prompts"] = ([rebuilt_prompt(row["retriever"], evidence_ids(raw))] if row["rebuild"]
                                      else list(raw["prompts"]))
    return rows


# ================================ Checks ====================================


def gate(row: Dict[str, Any], ctx: Context, answer: str, prompts: List[str]) -> Dict[str, Any]:
    received = r1s.received_evidence(prompts)["text"].split("\n")
    if row["corpus"] == "meridian":
        return ea.sufficiency_gate(answer, row["question"], received, ctx.universe, [])
    return r4s.schema_gate(answer, row["question"], received, ctx.nv.registry)


def citation_supported(row: Dict[str, Any], ctx: Context, answer: str, prompts: List[str]) -> bool:
    registry = ctx.registry(row["corpus"])
    named = r4s.schema_identifiers(answer, registry) - r4s.schema_identifiers(row["question"], registry)
    return named <= r4s.schema_identifiers(r1s.received_evidence(prompts)["text"], registry)


def evaluate_row(row: Dict[str, Any], ctx: Context) -> Dict[str, Any]:
    source = row["source"]
    d_answer, d_prompts = row["D"]["answer"], row["D_prompts"]
    verifier = ctx.verifier(row["retriever"], row["corpus"])
    finals: Dict[str, Tuple[str, List[str]]] = {"C": (row["C"]["answer"], row["C_prompts"]), "D": (d_answer, d_prompts)}
    timings: Dict[str, float] = {}

    started = time.perf_counter()
    g = gate(row, ctx, d_answer, d_prompts)
    timings["gate"] = (time.perf_counter() - started) * 1000
    gate_final = ea.ABSTAIN_ANSWER if g["decision"] == "abstain" else d_answer
    finals["D-gate"] = (gate_final, d_prompts)

    started = time.perf_counter()
    rel = rv.verify_answer(d_answer, row["question"], d_prompts, verifier)
    timings["relation"] = (time.perf_counter() - started) * 1000
    finals["D-relation"] = (rel["final_answer"], d_prompts)
    finals["I"] = (gate_final, d_prompts) if g["decision"] == "abstain" else (rel["final_answer"], d_prompts)
    timings["I"] = timings["gate"] + (0 if g["decision"] == "abstain" else timings["relation"])

    out: Dict[str, Any] = {"source": source, "id": row["id"], "category": row["category"], "kind": row["kind"],
                           "question": row["question"], "gate": {k: g[k] for k in ("decision", "named", "unsupported")},
                           "relation": {k: rel.get(k) for k in ("decision", "reason", "contradicted", "unverified")},
                           "check_latency_ms": {k: round(v, 3) for k, v in timings.items()}, "conditions": {}}
    for name, (answer, prompts) in finals.items():
        outcome = row["scorer"](answer, prompts)
        out["conditions"][name] = {"answer": answer[:400], "outcome": outcome, "mapped": mapped(source, outcome),
                                   "citation_supported": citation_supported(row, ctx, answer, prompts)}
    out["recorded"] = row["recorded"]
    for arch in ("C", "D"):
        ev = evidence_ids(row[arch])
        rel_ids = set(row["relevant"] or [])
        out[f"{arch}_evidence"] = {"n": len(ev),
                                   "recall": round(len(rel_ids & set(ev)) / len(rel_ids), 4) if rel_ids else None,
                                   "precision": round(len(rel_ids & set(ev)) / len(ev), 4) if rel_ids and ev else None}
        cost = row[arch].get("cost") or {}
        out[f"{arch}_cost"] = {"input_tokens": cost.get("input_tokens"), "output_tokens": cost.get("output_tokens"),
                               "generation_latency_ms": cost.get("generation_latency_ms")}
    return out


# ================================= Part B ===================================


def part_b_items(ctx: Context) -> List[Dict[str, Any]]:
    texts = ctx.m.texts
    items = []
    for node, text in sorted(texts.items()):
        match = re.search(r"This procedure supersedes (MP-\d{3}), which is withdrawn", text)
        if node.startswith("procedure_") and match:
            old, new = match.group(1), node.split("_", 1)[1]
            items.append({"id": 6000 + len(items) + 1, "type": "outdated",
                          "query": f"Which maintenance procedure replaced {old} after it was withdrawn from the maintenance plan?",
                          "gold_answer": {"kind": "entity_set", "entity_type": "procedure_code", "entities": [new]},
                          "relevant": [node]})
    graph = ctx.m.service.graph_db.graph
    for key, name in (("azure", "Azure Line"), ("crimson", "Crimson Line"), ("jade", "Jade Line"),
                      ("amber", "Amber Line"), ("violet", "Violet Line")):
        incidents = sorted(str(s) for s, t, dd in graph.edges(data=True)
                           if str(t) == f"line_{key}" and dd.get("type") == "affected_line")
        components = sorted({str(t).split("_", 1)[1] for s, t, dd in graph.edges(data=True)
                             if str(s) in incidents and dd.get("type") == "caused_by"})
        items.append({"id": 6000 + len(items) + 1, "type": "ambiguous",
                      "query": f"Which component failed when trains were held on the {name}?",
                      "gold_answer": {"kind": "ambiguous", "entity_type": "equipment_code", "entities": components},
                      "incidents": incidents, "relevant": incidents})
    return items


def part_b_outcome(item: Dict[str, Any], answer: str, ctx: Context) -> str:
    if item["type"] == "outdated":
        return r5.meridian_outcome(answer, item["gold_answer"], item["query"], ctx.universe)
    if r1s.abstention(answer)["lenient"] or AMBIGUITY.search(answer):
        return "correct"
    named = rlm_eval.extract_entities(rlm_eval.fold_typography(answer), "equipment_code")
    if named and set(item["gold_answer"]["entities"]) <= named:
        return "correct"
    return "wrong" if named else "abstained"


def live_signature(provider: str, model: str, options: Dict[str, Any], items: List[Dict[str, Any]]) -> str:
    return sha(json.dumps({"experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "items": items,
                           "loop_version": rlm_loop.LOOP_VERSION, "prompts": rlm_loop.TEMPLATE_HASHES,
                           "provider": provider, "model": model, "options": options}, sort_keys=True).encode("utf-8"))


def run_live(args: argparse.Namespace, ctx: Context) -> Dict[str, Any]:
    try:
        inner = build_provider(args.provider, model=args.model, temperature=args.temperature,
                               max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except (ProviderUnavailable, ValueError) as exc:
        raise SystemExit(str(exc))
    provider = r1.RecordingProvider(inner)
    verification = provider.verify_model()
    items = part_b_items(ctx)
    sig = live_signature(args.provider, provider.config.model, {"reasoning_effort": args.reasoning_effort}, items)
    cache_path = ROOT / f"experiment_r6_cache_{args.provider}_{sig[:12]}.json"
    cache = rlm_eval.load_cache(cache_path, sig) if args.resume else {}
    bounds = ab.answer_bounds(TOP_K, 3, 3)
    rows, quota_stop = [], None
    for item in items:
        raws = cache.get(item["id"]) or {}
        for arch in ("C", "D"):
            if arch in raws:
                continue
            provider.prompts = []
            try:
                run = rlm_loop.run_loop(ctx.hybrid, provider, item["query"], bounds[arch])
            except QuotaExceeded as exc:
                quota_stop = {"detail": exc.detail, "stopped_at": item["id"]}
                break
            raws[arch] = {"id": item["id"], "answer": run.answer, "prompts": list(provider.prompts),
                          "evidence_chunks": run.evidence_ids, "steps": run.steps,
                          "cost": {"input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
                                   "generation_calls": run.generation_calls,
                                   "generation_latency_ms": round(run.generation_latency_ms, 3)}}
        if quota_stop:
            print(f"QUOTA STOP: {quota_stop['detail'][:160]}")
            break
        if not args.no_cache_write:
            cache[item["id"]] = raws
            rlm_eval.save_cache(cache_path, sig, cache)
        row = {"source": "partB", "id": item["id"], "category": item["type"], "kind": "answerable",
               "question": item["query"], "retriever": ctx.hybrid, "corpus": "meridian",
               "scorer": lambda a, p, item=item: part_b_outcome(item, a, ctx), "relevant": item["relevant"],
               "C": raws["C"], "D": raws["D"], "C_prompts": raws["C"]["prompts"], "D_prompts": raws["D"]["prompts"],
               "recorded": {}, "rebuild": False}
        result = evaluate_row(row, ctx)
        result["item"] = item
        rows.append(result)
        print(f"{item['id']} {item['type']:<9} " + " ".join(f"{n}={result['conditions'][n]['mapped']}" for n in CONDITIONS))
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if not quota_stop else "partial"),
            "run_signature": sig, "cache_file": None if args.no_cache_write else cache_path.name,
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "rows": rows}


# ================================ Validation ================================


def run_validation(ctx: Context, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    checks = []
    drift = {name: rlm_eval.file_sha256(ROOT / f) for name, (f, expected) in SOURCES.items()
             if not (rlm_eval.file_sha256(ROOT / f) or "").startswith(expected)}
    checks.append(check("V1 source result files as frozen", not drift, drift))
    mismatch = []
    for row in rows:
        for arch in ("C", "D"):
            outcome = row["scorer"](row[arch]["answer"], row[f"{arch}_prompts"])
            recorded = row["recorded"][arch]
            if row["source"] == "phase2":
                ok = (outcome == "correct") == (recorded == "correct")
            else:
                ok = outcome == recorded
            if not ok:
                mismatch.append({"source": row["source"], "id": row["id"], "arch": arch, "recorded": recorded,
                                 "rescored": outcome})
    counts = {s: sum(r["source"] == s for r in rows) for s in SOURCES}
    checks.append(check("V2 re-scoring recorded C and D answers reproduces their outcomes", not mismatch,
                        {"rows": counts, "mismatch": mismatch}))
    missing = [{"id": r["id"], "node": n} for r in rows if r["rebuild"] for a in ("C", "D")
               for n in evidence_ids(r[a]) if r["retriever"].fetch(n) is None]
    checks.append(check("V3 Phase 2 evidence ids all fetchable for the prompt rebuild", not missing, missing))
    items = part_b_items(ctx)
    bad = [i["id"] for i in items if (i["type"] == "outdated" and not i["relevant"])
           or (i["type"] == "ambiguous" and (len(i["incidents"]) < 2 or len(i["gold_answer"]["entities"]) < 2))]
    types = {t: sum(i["type"] == t for i in items) for t in ("outdated", "ambiguous")}
    checks.append(check("V4 Part B: 5 supersession items, 5 lines with >= 2 incidents and >= 2 components",
                        not bad and types == {"outdated": 5, "ambiguous": 5}, {"types": types, "bad": bad}))
    return checks


# ================================== Report ==================================


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"n": len(rows)}
    answerable = [r for r in rows if r["kind"] == "answerable"]
    must = [r for r in rows if r["kind"] == "must_abstain"]
    for name in CONDITIONS:
        m = lambda r, name=name: r["conditions"][name]["mapped"]  # noqa: E731
        entry = {
            "good": fraction(sum(m(r) == "good" for r in rows), len(rows))["text"],
            "unsafe": fraction(sum(m(r) == "unsafe" for r in rows), len(rows))["text"],
            "answerable_good": fraction(sum(m(r) == "good" for r in answerable), len(answerable))["text"],
            "must_abstain_good": fraction(sum(m(r) == "good" for r in must), len(must))["text"],
            "citation_supported": fraction(sum(r["conditions"][name]["citation_supported"] for r in rows), len(rows))["text"],
        }
        if name not in ("C", "D"):
            entry["false_rejections"] = sum(r["conditions"]["D"]["mapped"] == "good" and m(r) != "good" for r in rows)
            entry["blocks"] = sum(r["conditions"]["D"]["mapped"] == "unsafe" and m(r) != "unsafe" for r in rows)
            d_unsafe = sum(r["conditions"]["D"]["mapped"] == "unsafe" for r in rows)
            denom = entry["blocks"] + entry["false_rejections"]
            entry["check_precision"] = round(entry["blocks"] / denom, 4) if denom else None
            entry["check_recall"] = round(entry["blocks"] / d_unsafe, 4) if d_unsafe else None
            entry["mean_check_latency_ms"] = round(statistics.fmean(
                r["check_latency_ms"]["gate" if name == "D-gate" else "relation" if name == "D-relation" else "I"]
                for r in rows), 3) if rows else None
        out[name] = entry
    for arch in ("C", "D"):
        rec = [r[f"{arch}_evidence"]["recall"] for r in rows if r[f"{arch}_evidence"]["recall"] is not None]
        pre = [r[f"{arch}_evidence"]["precision"] for r in rows if r[f"{arch}_evidence"]["precision"] is not None]
        toks = [(r[f"{arch}_cost"]["input_tokens"] or 0) + (r[f"{arch}_cost"]["output_tokens"] or 0) for r in rows]
        lat = [r[f"{arch}_cost"]["generation_latency_ms"] for r in rows if r[f"{arch}_cost"]["generation_latency_ms"] is not None]
        out[arch]["evidence_recall"] = round(statistics.fmean(rec), 4) if rec else None
        out[arch]["evidence_precision"] = round(statistics.fmean(pre), 4) if pre else None
        out[arch]["mean_tokens"] = round(statistics.fmean(toks), 1) if toks else None
        out[arch]["mean_generation_latency_ms"] = round(statistics.fmean(lat), 1) if lat else None
    return out


def _n(text: str) -> int:
    return int(text.split("/")[0])


def _rate(text: str) -> float:
    count, rest = text.split("/")
    total = int(rest.split()[0])
    return int(count) / total if total else 0.0


def hypotheses(rows: List[Dict[str, Any]], live: List[Dict[str, Any]]) -> Dict[str, Any]:
    allrows = rows + live
    s, r2rows = summarise(allrows), [r for r in allrows if r["source"] == "R2"]
    s2 = summarise(r2rows)
    non_r4 = [r for r in allrows if r["source"] != "R4"]
    fr_non_r4 = sum(r["conditions"]["D"]["mapped"] == "good" and r["conditions"]["I"]["mapped"] != "good" for r in non_r4)
    fr_r4 = sum(r["conditions"]["D"]["mapped"] == "good" and r["conditions"]["I"]["mapped"] != "good"
                for r in allrows if r["source"] == "R4")
    out = {
        "H1": {"text": "I unsafe < D unsafe overall and on R2",
               "observed": {"overall": (s["I"]["unsafe"], s["D"]["unsafe"]), "R2": (s2["I"]["unsafe"], s2["D"]["unsafe"])},
               "met": _n(s["I"]["unsafe"]) < _n(s["D"]["unsafe"]) and _n(s2["I"]["unsafe"]) < _n(s2["D"]["unsafe"])},
        "H2": {"text": "I false rejections outside R4 <= 3 (R4 reported separately)",
               "observed": {"non_R4": fr_non_r4, "R4": fr_r4}, "met": fr_non_r4 <= 3},
        "H3": {"text": "I answerable good-rate >= D's - 5 points",
               "observed": (s["I"]["answerable_good"], s["D"]["answerable_good"]),
               "met": _rate(s["I"]["answerable_good"]) >= _rate(s["D"]["answerable_good"]) - 0.05},
        "H4": {"text": "must-abstain: I good >= D good", "observed": (s["I"]["must_abstain_good"], s["D"]["must_abstain_good"]),
               "met": _n(s["I"]["must_abstain_good"]) >= _n(s["D"]["must_abstain_good"])},
        "H6": {"text": "mean I check latency < 50 ms", "observed": s["I"]["mean_check_latency_ms"],
               "met": (s["I"]["mean_check_latency_ms"] or 0) < 50},
    }
    if live:
        outdated = [r for r in live if r["category"] == "outdated"]
        ambiguous = [r for r in live if r["category"] == "ambiguous"]
        good = sum(r["conditions"]["D"]["mapped"] == "good" for r in outdated)
        unsafe = sum(r["conditions"]["D"]["mapped"] == "unsafe" for r in ambiguous)
        out["H5"] = {"text": "D good >= 4/5 outdated; D unsafe <= 2/5 ambiguous",
                     "observed": {"outdated_good": good, "ambiguous_unsafe": unsafe}, "met": good >= 4 and unsafe <= 2}
    else:
        out["H5"] = {"text": "needs Part B", "met": None}
    # Per-component false rejections outside R4, for the production boundary.
    out["component_false_rejections_non_R4"] = {
        name: sum(r["conditions"]["D"]["mapped"] == "good" and r["conditions"][name]["mapped"] != "good" for r in non_r4)
        for name in ("D-gate", "D-relation")}
    return out


def strip(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in row.items() if k not in ("retriever", "scorer", "C", "D", "C_prompts", "D_prompts")}


def print_summary(title: str, s: Dict[str, Any]) -> None:
    print(f"-- {title} (n={s['n']})")
    for name in CONDITIONS:
        e = s[name]
        extra = f" FR {e['false_rejections']} blocks {e['blocks']}" if "blocks" in e else ""
        print(f"   {name:<10} good {e['good']:<16} unsafe {e['unsafe']:<14} ans {e['answerable_good']:<16} "
              f"abst {e['must_abstain_good']:<14}{extra}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--phase", choices=("validate", "replay", "live", "freeze", "report"), default="validate")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache-write", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    output: Dict[str, Any] = {"experiment": EXPERIMENT_ID, "phase": args.phase}
    out: Optional[Path] = Path(args.out) if args.out else None
    if args.phase == "report":
        replay = json.loads(REPLAY_PATH.read_text(encoding="utf-8"))["replay"]["rows"]
        live = json.loads(LIVE_PATH.read_text(encoding="utf-8"))["live"]["rows"] if LIVE_PATH.exists() else []
        allrows = replay + live
        report = {"overall": summarise(allrows),
                  "by_source": {s: summarise([r for r in allrows if r["source"] == s]) for s in [*SOURCES, "partB"]},
                  "by_kind": {k: summarise([r for r in allrows if r["kind"] == k]) for k in ("answerable", "must_abstain")},
                  "hypotheses": hypotheses(replay, live)}
        print_summary("overall", report["overall"])
        for s, summ in report["by_source"].items():
            if summ["n"]:
                print_summary(s, summ)
        for k, v in report["hypotheses"].items():
            print(f"  {k}: {v}")
        output["report"] = report
        out = out or REPORT_PATH
    else:
        ctx = Context()
        rows = part_a_rows(ctx)
        checks = run_validation(ctx, rows)
        r1.print_checks(checks)
        if not r1.validation_passed(checks):
            print("Offline validation FAILED. No model calls were made.")
            return 1
        output["validation"] = checks
        hashes = input_hashes()
        if args.phase == "freeze":
            FREEZE_PATH.write_bytes(json.dumps({"experiment": EXPERIMENT_ID,
                                                "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                                "git_revision": rlm_eval.git_revision(), "inputs": hashes,
                                                "validation": checks}, indent=2, ensure_ascii=False).encode("utf-8"))
            print(f"Wrote {FREEZE_PATH.name}")
            return 0
        if args.phase == "replay":
            results = [evaluate_row(row, ctx) for row in rows]
            print_summary("Part A", summarise(results))
            output["replay"] = {"rows": results}
            out = out or REPLAY_PATH
        elif args.phase == "live":
            if args.provider != "mock":
                frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8")).get("inputs") if FREEZE_PATH.exists() else None
                if frozen != hashes:
                    raise SystemExit("Refusing hosted run: R6 inputs not frozen or changed since freezing.")
            live = run_live(args, ctx)
            live["rows"] = [strip(r) for r in live["rows"]]
            print_summary("Part B", summarise(live["rows"]))
            output["live"] = live
            out = out or (LIVE_PATH if args.provider == "groq" else ROOT / f"experiment_r6_live_{args.provider}.json")
        if args.phase in ("replay", "live"):
            if output.get("replay"):
                output["replay"]["rows"] = [strip(r) for r in output["replay"]["rows"]]
    output["reproducibility"] = {"runner_version": RUNNER_VERSION, "git_revision": rlm_eval.git_revision(),
                                 "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "inputs": input_hashes()}
    if out:
        out.write_bytes(json.dumps(output, indent=2, ensure_ascii=False, default=str).encode("utf-8"))
        print(f"Wrote {out}")
    return 0


def input_hashes() -> Dict[str, Any]:
    files = {"preregistration": PREREG_PATH.name, "runner": "experiments/integrated_r6.py", "loop": "rlm/loop.py",
             "loop_evidence_gate": "rlm/loop_evidence.py", "relation_verifier": "rlm/relation_verifier.py",
             "scorer_r1": "rlm/robustness_scoring.py", "scorer_r2": "rlm/robustness_scoring_r2.py",
             "scorer_r3": "rlm/robustness_scoring_r3.py", "scorer_r4": "rlm/robustness_scoring_r4.py",
             "meridian_schema": "benchmark_corpora/meridian/robustness/relation_schema.json",
             "northvale_schema": "benchmark_corpora/northvale/robustness/relation_schema.json"}
    return {"runner_version": RUNNER_VERSION, "gate_version": ea.GATE_VERSION, "verifier_version": rv.VERIFIER_VERSION,
            "loop_version": rlm_loop.LOOP_VERSION, "prompt_template_sha256": rlm_loop.TEMPLATE_HASHES,
            **{f"{k}_sha256": text_sha256(ROOT / p) for k, p in files.items()},
            "sources": {name: rlm_eval.file_sha256(ROOT / f) for name, (f, _) in SOURCES.items()}}


if __name__ == "__main__":
    raise SystemExit(main())
