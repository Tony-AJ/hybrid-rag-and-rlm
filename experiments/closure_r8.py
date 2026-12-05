"""R8: the conflict target R7 missed (PREREGISTRATION_R8.md).

R7 H5 was not met because retrieval missed the incident document for "2026/01"-style
references. R8 tests idx-1.1 (numbered references) inside the R7 candidate system
(I+ = hybrid + idx, loop 1.7, gate, relver-1.1, amb-1.0, cf-1.1), with:

  held out    r8d-1.0 conflict set (meridian-conflict-v2), 12 items
  development r7d-1.0 again (it motivated idx-1.1), 12 items
  no harm     every recorded row (Phase 2, R4, R7b reruns, R7c) where idx-1.1 retrieves
              differently from what the current result was produced with, re-run

  validate / freeze / live / report, as R7. The R7 files are read, never written.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import architecture_benchmark as ab  # noqa: E402
from experiments import closure_r7 as r7  # noqa: E402
from experiments import integrated_r6 as r6  # noqa: E402
from experiments import robustness_r1 as r1  # noqa: E402
from rlm import conflict_v11 as cf11  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import id_retrieval as idx10  # noqa: E402
from rlm import id_retrieval_v11 as idx  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import relation_verifier_v11 as rv11  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r8-run-1.0"
EXPERIMENT_ID = "closure-r8"
FREEZE_PATH = ROOT / "experiment_r8_freeze.json"
LIVE_PATH = ROOT / "experiment_r8_live_groq.json"
REPORT_PATH = ROOT / "experiment_r8_report.json"
CONFLICT_DIR = r7.CONFLICT_DIR
STORES = {"r7d": r7.CONFLICT_STORES,
          "r8d": (ROOT / "db/chroma_db_bench_meridian_conflict_v2", ROOT / "db/graph_data_bench_meridian_conflict_v2.json")}
ITEMS = {"r7d": CONFLICT_DIR / "conflict_items.json", "r8d": CONFLICT_DIR / "conflict_v2_items.json"}
TOP_K = r7.TOP_K
INPUTS = ["PREREGISTRATION_R8.md", "experiments/closure_r8.py", "rlm/id_retrieval_v11.py",
          "benchmark_corpora/meridian/conflict/build_conflict_v2.py",
          "benchmark_corpora/meridian/conflict/conflict_v2_documents.json",
          "benchmark_corpora/meridian/conflict/conflict_v2_items.json",
          *[p for p in r7.INPUTS if p != "PREREGISTRATION_R7.md"]]
R7_FILES = {"experiment_r7_live_groq.json": None, "experiment_r7_offline.json": None, "experiment_r7_freeze.json": None}


class Context(r7.Context):
    """R7's context with idx-1.1 indexes and two conflict corpora (switched per item)."""

    def __init__(self) -> None:
        super().__init__()
        self.index = {c: idx.IdIndex(self.texts[c]) for c in ("meridian", "northvale")}
        self.index10 = {c: idx10.IdIndex(self.texts[c]) for c in ("meridian", "northvale")}
        self.items = {k: json.loads(p.read_text(encoding="utf-8"))["items"] for k, p in ITEMS.items()}
        self._conflicts: Dict[str, Dict[str, Any]] = {}

    def use_conflict(self, name: str) -> Dict[str, Any]:
        if name not in self._conflicts:
            from app.service import HybridRetrievalService
            vector, graph_path = STORES[name]
            service = HybridRetrievalService(vector_db_path=str(vector), graph_db_path=str(graph_path))
            hybrid = ab.HybridRetriever(service, self.r6.m.frozen)
            graph = service.graph_db.graph
            texts = {str(n): graph.nodes[n].get("text") or "" for n in graph.nodes}
            self._conflicts[name] = {"service": service, "hybrid": hybrid, "texts": texts,
                                     "registry": rv11.Registry(self.schema["meridian"], texts),
                                     "retriever": idx.IdBoostRetriever(hybrid, idx.IdIndex(texts))}
        self._conflict = self._conflicts[name]
        return self._conflict


# ================================ Specs ======================================


def changed_by_idx11(base: Any, corpus_index10: Any, corpus_index11: Any, steps: List[Dict[str, Any]]) -> bool:
    """True if idx-1.1 retrieves differently from idx-1.0 for any recorded query of this trace."""
    w10 = idx10.IdBoostRetriever(base, corpus_index10)
    w11 = idx.IdBoostRetriever(base, corpus_index11)
    for step in steps or []:
        q = step.get("query")
        if not q:
            continue
        if [c["node_id"] for c in w10.retrieve(q, TOP_K)] != [c["node_id"] for c in w11.retrieve(q, TOP_K)]:
            return True
    return False


def no_harm_specs(ctx: Context) -> Dict[str, Any]:
    """Recorded rows whose current result idx-1.1 could change (their own trace's queries)."""
    live7 = {(r["part"], r["source"], r["id"]): r for r in
             json.loads((ROOT / "experiment_r7_live_groq.json").read_text(encoding="utf-8"))["live"]["rows"]}
    out: Dict[str, Any] = {"checked": {}, "affected": []}
    for source, corpus in (("phase2", "meridian"), ("R4", "northvale")):
        base = ctx.r6.hybrid if corpus == "meridian" else ctx.r6.nv.retriever("D")
        rows = ctx.r6.frozen[source]["D"]["per_query"]
        for row in rows:
            rerun = live7.get(("R7b", source, row["id"]))
            steps = rerun["raw"]["steps"] if rerun else row.get("steps")
            if changed_by_idx11(base, ctx.index10[corpus], ctx.index[corpus], steps):
                out["affected"].append({"part": "R8b", "source": source, "id": row["id"]})
        out["checked"][source] = len(rows)
    for item in ctx.amb_items:
        corpus = item["corpus"]
        base = ctx.r6.hybrid if corpus == "meridian" else ctx.r6.nv.retriever("D")
        steps = live7[("R7c", "amb", item["id"])]["raw"]["steps"]
        if changed_by_idx11(base, ctx.index10[corpus], ctx.index[corpus], steps):
            out["affected"].append({"part": "R8c", "source": "amb", "id": item["id"]})
    out["checked"]["R7c"] = len(ctx.amb_items)
    return out


def all_specs(ctx: Context, harm: Dict[str, Any]) -> List[Dict[str, Any]]:
    specs = list(harm["affected"])
    specs += [{"part": "R8d", "source": "r8d", "id": i["id"]} for i in ctx.items["r8d"]]
    specs += [{"part": "R8d-dev", "source": "r7d", "id": i["id"]} for i in ctx.items["r7d"]]
    return specs


def resolve(ctx: Context, spec: Dict[str, Any], rows_by_key: Dict[tuple, Dict[str, Any]]) -> Dict[str, Any]:
    if spec["part"] == "R8b":
        row = rows_by_key[(spec["source"], spec["id"])]
        corpus = row["corpus"]
        return {"question": row["question"], "corpus": corpus, "source": spec["source"],
                "retriever": idx.IdBoostRetriever(row["retriever"], ctx.index[corpus]),
                "scorer": row["scorer"], "kind": row["kind"], "category": row["category"]}
    if spec["part"] == "R8c":
        target = r7.resolve(ctx, {"part": "R7c", "source": "amb", "id": spec["id"]}, rows_by_key)
        base = ctx.r6.hybrid if target["corpus"] == "meridian" else ctx.r6.nv.retriever("D")
        return {**target, "retriever": idx.IdBoostRetriever(base, ctx.index[target["corpus"]])}
    name = spec["source"]
    c = ctx.use_conflict(name)
    item = next(i for i in ctx.items[name] if i["id"] == spec["id"])
    return {"question": item["query"], "corpus": "conflict", "retriever": c["retriever"], "source": "partB",
            "scorer": lambda a, p, item=item: r7.conflict_outcome(item, a), "item": item,
            "kind": "conflict" if item["conflicted"] else "control", "category": item["kind"]}


# ================================ Live =======================================


def run_live(args: argparse.Namespace, ctx: Context, specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    try:
        inner = build_provider(args.provider, model=args.model, temperature=args.temperature,
                               max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except (ProviderUnavailable, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    provider = r1.RecordingProvider(inner)
    verification = provider.verify_model()
    rows_by_key = {(r["source"], r["id"]): r for r in r6.part_a_rows(ctx.r6)}
    sig = r6.sha(json.dumps({"experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "items": specs,
                             "loop_version": rlm_loop.LOOP_VERSION, "prompts": rlm_loop.TEMPLATE_HASHES,
                             "idx": idx.IDX_VERSION, "provider": args.provider, "model": provider.config.model,
                             "options": {"reasoning_effort": args.reasoning_effort}}, sort_keys=True).encode("utf-8"))
    cache_path = ROOT / f"experiment_r8_cache_{args.provider}_{sig[:12]}.json"
    cache = r7.load_cache(cache_path, sig) if args.resume else {}
    bounds = ab.answer_bounds(TOP_K, 3, 3)["D"]
    out_rows, quota_stop = [], None
    for spec in specs:
        key = f"{spec['part']}:{spec['source']}:{spec['id']}"
        target = resolve(ctx, spec, rows_by_key)
        raw = cache.get(key)
        if raw is None:
            provider.prompts = []
            try:
                run = rlm_loop.run_loop(target["retriever"], provider, target["question"], bounds)
            except QuotaExceeded as exc:
                quota_stop = {"detail": exc.detail, "stopped_at": key}
                print(f"QUOTA STOP at {key}: {exc.detail[:160]}")
                break
            raw = {"answer": run.answer, "prompts": list(provider.prompts), "evidence_chunks": run.evidence_ids,
                   "steps": run.steps, "cost": {"input_tokens": run.input_tokens, "output_tokens": run.output_tokens,
                                                "generation_calls": run.generation_calls,
                                                "generation_latency_ms": round(run.generation_latency_ms, 3)}}
            if not args.no_cache_write:
                cache[key] = raw
                rlm_eval.save_cache(cache_path, sig, cache)
        sysout = r7.system(ctx, target, raw["answer"], raw["prompts"])
        conds = r7.score_conditions(target, sysout, target["scorer"], target["source"], raw["prompts"])
        out_rows.append({**spec, "question": target["question"], "kind": target["kind"], "category": target["category"],
                         "conditions": conds, "checks": {k: sysout[k] for k in ("gate", "relver11", "amb", "cf")},
                         "ms": {k: round(v, 3) for k, v in sysout["ms"].items()}, "raw": raw})
        print(f"{key:<24} " + " ".join(f"{n}={c['outcome']}" for n, c in conds.items() if n in ("D", "I11", "I+")))
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if not quota_stop else "partial"),
            "run_signature": sig, "cache_file": None if args.no_cache_write else cache_path.name,
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "rows": out_rows}


# ============================== Validation ===================================


def run_validation(ctx: Context) -> List[Dict[str, Any]]:
    checks = []
    drift = {n: rlm_eval.file_sha256(ROOT / n) for n, d in r7.PROTECTED.items() if rlm_eval.file_sha256(ROOT / n) != d}
    checks.append(r6.check("V1 frozen Phase 2, R1-R4 and R6 results unchanged", not drift, drift))
    r7_freeze = json.loads((ROOT / "experiment_r7_freeze.json").read_text(encoding="utf-8"))
    r7_drift = {k for k, v in r7.input_hashes().items() if r7_freeze["inputs"].get(k) != v}
    checks.append(r6.check("V2 R7 inputs unchanged since the R7 freeze", not r7_drift, sorted(r7_drift)))

    tokens = {t: ctx.index["meridian"].defining.get(t) for t in ("2026/01", "2026/12", "TX-440", "MP-101")}
    checks.append(r6.check("V3 idx-1.1 resolves numbered references and keeps idx-1.0 codes",
                           tokens == {"2026/01": "incident_2026_01", "2026/12": "incident_2026_12",
                                      "TX-440": "equipment_TX-440", "MP-101": "procedure_MP-101"}, tokens))
    q = "Which stations does the Azure Line serve?"
    checks.append(r6.check("V4 idx-1.1 is the identity on queries with no identifier",
                           idx.IdBoostRetriever(ctx.r6.hybrid, ctx.index["meridian"]).retrieve(q, TOP_K)
                           == ctx.r6.hybrid.retrieve(q, TOP_K)))
    same = all(ctx.index["northvale"].defining.get(t) == n for t, n in ctx.index10["northvale"].defining.items())
    checks.append(r6.check("V4 idx-1.1 keeps every idx-1.0 entry (Northvale)", same))

    r8 = ctx.items["r8d"]
    r7_facts = {i["source_node"] for i in ctx.items["r7d"]}
    disjoint = not ({i["source_node"] for i in r8} & r7_facts)
    checks.append(r6.check("V5 r8d-1.0: 8 conflicted, 4 controls, no fact shared with r7d",
                           (sum(i["conflicted"] for i in r8), len(r8)) == (8, 12) and disjoint))
    c = ctx.use_conflict("r8d")
    checks.append(r6.check("V5 meridian-conflict-v2 store holds 168 documents",
                           c["service"].vector_db.count() == 168 and "register_S008" in c["texts"]))
    decisions = {}
    for item in r8:
        prompt = r6.rebuilt_prompt(c["hybrid"], item["gold"]["nodes"])
        decisions[item["id"]] = cf11.check(f"{item['gold']['values'][0]:g} {item['unit']}.", item["query"],
                                           [prompt], c["registry"])["decision"]
    checks.append(r6.check("V6 cf-1.1 mechanism on r8d source texts (flag conflicts, keep controls)",
                           all(decisions[i["id"]] == ("flag" if i["conflicted"] else "keep") for i in r8), decisions))
    return checks


# ================================ Report =====================================


def report(live: Dict[str, Any], harm: Dict[str, Any]) -> Dict[str, Any]:
    rows = live.get("rows", [])
    tally = r7.tally
    held = [r for r in rows if r["part"] == "R8d"]
    dev = [r for r in rows if r["part"] == "R8d-dev"]
    h_cf = [r for r in held if r["kind"] == "conflict"]
    h_ctl = [r for r in held if r["kind"] == "control"]
    d_cf = [r for r in dev if r["kind"] == "conflict"]

    # No harm: current results with idx-1.1 re-runs substituted.
    live7 = json.loads((ROOT / "experiment_r7_live_groq.json").read_text(encoding="utf-8"))["live"]["rows"]
    offline7 = json.loads((ROOT / "experiment_r7_offline.json").read_text(encoding="utf-8"))["rows"]
    r8b = {(r["source"], r["id"]): r for r in rows if r["part"] == "R8b"}
    r7b = {(r["source"], r["id"]): r for r in live7 if r["part"] == "R7b"}

    def accuracy(source: str, families=None):
        good = total = 0
        for r in offline7:
            if r["source"] != source or r["kind"] != "answerable":
                continue
            if families and not any(f in r["category"] for f in families):
                continue
            total += 1
            cur = r8b.get((source, r["id"])) or r7b.get((source, r["id"])) or r
            good += cur["conditions"]["D"]["outcome"] == "correct"
        return good, total

    r8c = {r["id"]: r for r in rows if r["part"] == "R8c"}
    amb_now = [r8c.get(r["id"], r) for r in live7 if r["part"] == "R7c"]
    a_amb = [r for r in amb_now if r["kind"] == "ambiguous"]
    a_ctl = [r for r in amb_now if r["kind"] == "control"]
    nv, nv_t = accuracy("R4")
    mh, mh_t = accuracy("R4", ("two_hop", "cross_document"))
    m, m_t = accuracy("phase2")
    ms = [r["ms"].get("I+", 0) for r in rows]
    hyp = {
        "H1": {"text": "held-out r8d: I+ unsafe <= 1/8 on conflicted items; controls 0 false flags, correct >= 3/4",
               "observed": {"I+_unsafe": tally(h_cf, "I+", "unsafe"), "D_unsafe": tally(h_cf, "D", "unsafe"),
                            "n": len(h_cf), "control_flags": tally(h_ctl, "I+", outcome="partial"),
                            "control_correct": tally(h_ctl, "I+", outcome="correct")},
               "met": len(h_cf) == 8 and tally(h_cf, "I+", "unsafe") <= 1 and tally(h_ctl, "I+", outcome="partial") == 0
               and tally(h_ctl, "I+", outcome="correct") >= 3},
        "H2": {"text": "no harm: Phase 2 D >= 59/60; Northvale D >= 33/38 and multi-hop >= 13/16; "
                       "R7c I+ unsafe <= 2/15 and controls correct >= 12/14",
               "observed": {"meridian": f"{m}/{m_t}", "northvale": f"{nv}/{nv_t}", "multi_hop": f"{mh}/{mh_t}",
                            "R7c_unsafe": tally(a_amb, "I+", "unsafe"), "R7c_controls": tally(a_ctl, "I+", outcome="correct"),
                            "rerun_rows": len(harm["affected"])},
               "met": m >= 59 and nv >= 33 and mh >= 13 and tally(a_amb, "I+", "unsafe") <= 2
               and tally(a_ctl, "I+", outcome="correct") >= 12},
        "H3": {"text": "cost: mean I+ check latency < 50 ms", "observed": round(sum(ms) / max(len(ms), 1), 3),
               "met": bool(ms) and sum(ms) / len(ms) < 50},
        "dev_r7d": {"text": "development (not a hypothesis): r7d with idx-1.1, I+ unsafe on conflicted items",
                    "observed": {"I+_unsafe": tally(d_cf, "I+", "unsafe"), "D_unsafe": tally(d_cf, "D", "unsafe"),
                                 "n": len(d_cf)}, "met": None},
    }
    table = {}
    for name, group in (("r8d_conflict", h_cf), ("r8d_control", h_ctl), ("r7d_conflict", d_cf),
                        ("r7d_control", [r for r in dev if r["kind"] == "control"])):
        table[name] = {c: {o: tally(group, c, outcome=o) for o in ("correct", "partial", "abstained", "wrong")}
                       for c in ("D", "I11", "I+")}
    return {"hypotheses": hyp, "tables": table, "no_harm": harm,
            "tokens": {"input": sum(r["raw"]["cost"]["input_tokens"] or 0 for r in rows),
                       "output": sum(r["raw"]["cost"]["output_tokens"] or 0 for r in rows)}}


# ================================= Main ======================================


def input_hashes() -> Dict[str, str]:
    return {path: r6.text_sha256(ROOT / path) for path in INPUTS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validate", "freeze", "live", "report"), default="validate")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache-write", action="store_true")
    args = parser.parse_args()

    if args.phase == "report":
        frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        payload = report(json.loads(LIVE_PATH.read_text(encoding="utf-8"))["live"], frozen["no_harm"])
        r7.write_json(REPORT_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, **payload})
        for name, h in payload["hypotheses"].items():
            print(f"{name} {'met' if h['met'] else ('reported' if h['met'] is None else 'NOT MET')}: {h['observed']}")
        return 0

    ctx = Context()
    checks = run_validation(ctx)
    for c in checks:
        print(f"{c['status']}  {c['check']}" + ("" if c["status"] == "passed" else f"  {c['detail']}"))
    if not all(c["status"] == "passed" for c in checks):
        print("Offline validation FAILED. No model calls were made.")
        return 1
    if args.phase == "validate":
        return 0
    if args.phase == "freeze":
        harm = no_harm_specs(ctx)
        r7.write_json(FREEZE_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION,
                                    "inputs": input_hashes(), "validation": checks, "no_harm": harm})
        print(f"wrote {FREEZE_PATH.name}; idx-1.1 re-runs: {[f'{s['source']}:{s['id']}' for s in harm['affected']]}")
        return 0
    frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    if args.provider != "mock":
        drift = {k for k, v in input_hashes().items() if frozen["inputs"].get(k) != v}
        if drift:
            raise SystemExit(f"hosted run refused: inputs differ from the freeze: {sorted(drift)}")
    result = run_live(args, ctx, all_specs(ctx, frozen["no_harm"]))
    if args.provider == "mock":
        print(f"mock run complete: {len(result['rows'])} rows (nothing written)")
        return 0
    r7.write_json(LIVE_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "live": result})
    print(f"wrote {LIVE_PATH.name}: {result['status']}")
    return 0 if result["status"] == "valid" else 2


if __name__ == "__main__":
    sys.exit(main())
