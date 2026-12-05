"""R7: closing the targets Phase 3 missed (PREREGISTRATION_R7.md).

  validate  offline checks V1-V6 (no model calls)
  offline   R7a relver-1.1 replay, harm checks of amb-1.0 / cf-1.0 on 192 recorded rows,
            R6 Part B development rows, idx-1.0 retrieval analysis
  freeze    validate, then record input hashes
  live      hosted D runs: R7b affected rows (Meridian Phase 2 + Northvale R4) with idx-1.0,
            R7c ambiguity items (29), R7d conflict items (12); resumable cache
  report    hypotheses H1-H7 from the offline and live files

The frozen Phase 2 / R1-R6 results are read, never written. I+ is the candidate
system: hybrid + idx-1.0 retrieval, loop 1.7, gate, relver-1.1, amb-1.0, cf-1.0.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import architecture_benchmark as ab  # noqa: E402
from experiments import integrated_r6 as r6  # noqa: E402
from experiments import robustness_r1 as r1  # noqa: E402
from rlm import ambiguity as amb  # noqa: E402
from rlm import conflict as cf  # noqa: E402
from rlm import conflict_v11 as cf11  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import id_retrieval as idx  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import loop_evidence as ea  # noqa: E402
from rlm import relation_verifier_v11 as rv11  # noqa: E402
from rlm import robustness_scoring as r1s  # noqa: E402
from rlm import robustness_scoring_r4 as r4s  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r7-run-1.0"
EXPERIMENT_ID = "closure-r7"
PREREG_PATH = ROOT / "PREREGISTRATION_R7.md"
FREEZE_PATH = ROOT / "experiment_r7_freeze.json"
OFFLINE_PATH = ROOT / "experiment_r7_offline.json"
LIVE_PATH = ROOT / "experiment_r7_live_groq.json"
REPORT_PATH = ROOT / "experiment_r7_report.json"
AMB_DATASET = ROOT / "benchmark_corpora" / "r7c_ambiguity.json"
CONFLICT_DIR = ROOT / "benchmark_corpora" / "meridian" / "conflict"
SCHEMA11 = {"meridian": ROOT / "benchmark_corpora/meridian/robustness/relation_schema_v11.json",
            "northvale": ROOT / "benchmark_corpora/northvale/robustness/relation_schema_v11.json"}
CONFLICT_STORES = (ROOT / "db/chroma_db_bench_meridian_conflict", ROOT / "db/graph_data_bench_meridian_conflict.json")
TOP_K = 5
FLAG = r6.AMBIGUITY
CONFLICT_WORDS = re.compile(r"conflict|disagree|inconsistent|contradict|differ", re.IGNORECASE)
INPUTS = ["PREREGISTRATION_R7.md", "experiments/closure_r7.py", "experiments/build_r7_ambiguity.py",
          "rlm/relation_verifier_v11.py", "rlm/ambiguity.py", "rlm/conflict.py", "rlm/conflict_v11.py", "rlm/id_retrieval.py",
          "benchmark_corpora/r7c_ambiguity.json", "benchmark_corpora/meridian/conflict/build_conflict.py",
          "benchmark_corpora/meridian/conflict/conflict_documents.json",
          "benchmark_corpora/meridian/conflict/conflict_items.json",
          "benchmark_corpora/meridian/robustness/relation_schema_v11.json",
          "benchmark_corpora/northvale/robustness/relation_schema_v11.json",
          "experiments/integrated_r6.py", "rlm/relation_verifier.py", "rlm/loop.py", "rlm/loop_evidence.py"]
R6_CACHE = "experiment_r6_cache_groq_d9d2cd812aba.json"
PROTECTED = {**{name: digest for name, digest in r6.SOURCES.values()},
             R6_CACHE: "aa0325bd6af43875d0711cc46112959a0f5abadee3ece5c6c53d808fdeb4c2c9",
             "experiment_r6_live_groq_frozen.json": "a33778875044697c53b4d0e5427be2e3c9d95bd55ede9aefce08ea5683449f6a"}

sha = r6.sha
text_sha256 = r6.text_sha256
check = r6.check


# ================================ Context ===================================


class Context:
    def __init__(self) -> None:
        self.r6 = r6.Context()
        self.texts = {"meridian": self.r6.m.texts, "northvale": self.r6.nv.texts}
        self.schema = {c: rv11.load_schema(p) for c, p in SCHEMA11.items()}
        self.registry = {c: rv11.Registry(self.schema[c], self.texts[c]) for c in ("meridian", "northvale")}
        self.index = {c: idx.IdIndex(self.texts[c]) for c in ("meridian", "northvale")}
        self.amb_items = json.loads(AMB_DATASET.read_text(encoding="utf-8"))["items"]
        self.conflict_items = json.loads((CONFLICT_DIR / "conflict_items.json").read_text(encoding="utf-8"))["items"]
        self._graphs: Dict[int, Any] = {}
        self._conflict: Optional[Dict[str, Any]] = None

    def conflict(self) -> Dict[str, Any]:
        """The conflict corpus: separate stores, the Meridian schema v1.1 over its texts."""
        if self._conflict is None:
            from app.service import HybridRetrievalService
            service = HybridRetrievalService(vector_db_path=str(CONFLICT_STORES[0]), graph_db_path=str(CONFLICT_STORES[1]))
            hybrid = ab.HybridRetriever(service, self.r6.m.frozen)
            graph = service.graph_db.graph
            texts = {str(n): graph.nodes[n].get("text") or "" for n in graph.nodes}
            registry = rv11.Registry(self.schema["meridian"], texts)
            self._conflict = {"service": service, "hybrid": hybrid, "texts": texts, "registry": registry,
                              "retriever": idx.IdBoostRetriever(hybrid, idx.IdIndex(texts))}
        return self._conflict

    def registry_for(self, corpus: str) -> rv11.Registry:
        return self.conflict()["registry"] if corpus == "conflict" else self.registry[corpus]

    def verifier(self, retriever: Any, corpus: str) -> rv11.Verifier:
        schema = self.schema["meridian" if corpus == "conflict" else corpus]

        def fetch_text(node: str) -> Optional[str]:
            chunk = retriever.fetch(node)
            return chunk.get("text") if chunk else None
        return rv11.Verifier(schema, self.registry_for(corpus), fetch_text, retriever.relations)

    def graph(self, retriever: Any, corpus: str) -> amb.Graph:
        # Keyed by id(), so the retriever is kept alive with its graph: a freed retriever's id could
        # otherwise be reused by a new one and return another corpus's graph (deviation D3).
        key = id(retriever)
        if key not in self._graphs or self._graphs[key][0] is not retriever:
            self._graphs[key] = (retriever, amb.Graph(retriever, self.registry_for(corpus).types))
        return self._graphs[key][1]


# ============================ The candidate system ==========================


def system(ctx: Context, row: Dict[str, Any], answer: str, prompts: List[str]) -> Dict[str, Any]:
    """D's answer through I (R6), I11 (relver-1.1) and I+ (I11, then amb-1.0, then cf-1.0)."""
    corpus, question, retriever = row["corpus"], row["question"], row["retriever"]
    out: Dict[str, Any] = {"finals": {"D": answer}, "ms": {}}
    started = time.perf_counter()
    gate_row = {"corpus": "meridian" if corpus == "conflict" else corpus, "question": question}
    g = r6.gate(gate_row, ctx.r6, answer, prompts)
    out["ms"]["gate"] = (time.perf_counter() - started) * 1000
    gated = g["decision"] == "abstain"
    out["gate"] = g["decision"]

    if corpus != "conflict":
        rel10 = r6.rv.verify_answer(answer, question, prompts, ctx.r6.verifier(retriever, corpus))
        out["finals"]["I"] = ea.ABSTAIN_ANSWER if gated else rel10["final_answer"]

    verifier = ctx.verifier(retriever, corpus)
    started = time.perf_counter()
    rel = rv11.verify_answer(answer, question, prompts, verifier)
    out["ms"]["relver11"] = (time.perf_counter() - started) * 1000
    i11 = ea.ABSTAIN_ANSWER if gated else rel["final_answer"]
    out["finals"]["I11"] = i11
    out["relver11"] = {k: rel.get(k) for k in ("decision", "reason", "contradicted", "unverified")}

    started = time.perf_counter()
    a = amb.check(i11, question, verifier, retriever, ctx.graph(retriever, corpus))
    out["ms"]["amb"] = (time.perf_counter() - started) * 1000
    out["finals"]["I11+amb"] = a["final_answer"]
    out["amb"] = {k: a.get(k) for k in ("decision", "reason", "candidates")}

    registry = ctx.registry_for(corpus)
    started = time.perf_counter()
    c_only = cf11.check(i11, question, prompts, registry)
    c = cf11.check(a["final_answer"], question, prompts, registry)
    out["ms"]["cf"] = (time.perf_counter() - started) * 1000 / 2
    out["finals"]["I11+cf"] = c_only["final_answer"]
    out["finals"]["I+"] = c["final_answer"]
    # cf-1.0 as registered (deviation D1): reported, not part of I+.
    out["finals"]["I11+amb+cf10"] = cf.check(a["final_answer"], question, prompts, registry)["final_answer"]
    out["cf"] = {k: c.get(k) for k in ("decision", "reason", "conflicts")}
    out["ms"]["I+"] = out["ms"]["gate"] + (0 if gated else out["ms"]["relver11"] + out["ms"]["amb"] + out["ms"]["cf"])
    return out


def score_conditions(row: Dict[str, Any], sysout: Dict[str, Any], scorer, source: str, prompts: List[str]) -> Dict[str, Any]:
    result = {}
    for name, answer in sysout["finals"].items():
        outcome = scorer(answer, prompts)
        result[name] = {"answer": answer[:400], "outcome": outcome, "mapped": r6.mapped(source, outcome)}
    return result


# ================================ Offline ===================================


def offline(ctx: Context) -> Dict[str, Any]:
    rows = r6.part_a_rows(ctx.r6)
    evaluated = []
    for row in rows:
        sysout = system(ctx, row, row["D"]["answer"], row["D_prompts"])
        conds = score_conditions(row, sysout, row["scorer"], row["source"], row["D_prompts"])
        evaluated.append({"source": row["source"], "id": row["id"], "category": row["category"], "kind": row["kind"],
                          "question": row["question"], "conditions": conds,
                          "checks": {k: sysout[k] for k in ("gate", "relver11", "amb", "cf")},
                          "ms": {k: round(v, 3) for k, v in sysout["ms"].items()}})

    # Development set (declared): R6 Part B recorded D answers and prompts (R6 cache).
    live6 = json.loads((ROOT / "experiment_r6_live_groq_frozen.json").read_text(encoding="utf-8"))
    cache6 = json.loads((ROOT / R6_CACHE).read_text(encoding="utf-8"))["rows"]
    dev = []
    for rec in live6["live"]["rows"]:
        item = rec["item"]
        raw = cache6[str(item["id"])]["D"]
        row = {"corpus": "meridian", "question": item["query"], "retriever": ctx.r6.hybrid}
        sysout = system(ctx, row, raw["answer"], raw["prompts"])
        dev.append({"id": item["id"], "type": item["type"], "finals": {k: v[:300] for k, v in sysout["finals"].items()},
                    "outcomes": {k: r6.part_b_outcome(item, v, ctx.r6) for k, v in sysout["finals"].items()}})

    retrieval = idx_analysis(ctx)
    return {"rows": evaluated, "development_partB": dev, "idx": retrieval}


def idx_analysis(ctx: Context) -> Dict[str, Any]:
    """Which recorded D rows would see a different retrieval under idx-1.0 (=> must be re-run)."""
    out: Dict[str, Any] = {}
    sources = {"phase2": ("meridian", ctx.r6.hybrid, ctx.r6.frozen["phase2"]["D"]["per_query"]),
               "R4": ("northvale", ctx.r6.nv.retriever("D"), ctx.r6.frozen["R4"]["D"]["per_query"])}
    for source, (corpus, base, rows) in sources.items():
        wrapped = idx.IdBoostRetriever(base, ctx.index[corpus])
        affected, reproduced, calls = [], 0, 0
        for row in rows:
            changed = False
            for step in row.get("steps") or []:
                if not step.get("query") or step.get("retrieved") is None:
                    continue
                calls += 1
                now = [c["node_id"] for c in base.retrieve(step["query"], TOP_K)]
                reproduced += now == list(step["retrieved"])
                boosted = [c["node_id"] for c in wrapped.retrieve(step["query"], TOP_K)]
                if boosted != list(step["retrieved"]):
                    changed = True
            if changed:
                affected.append(row["id"])
        out[source] = {"rows": len(rows), "retrieval_calls": calls, "base_reproduces_recorded": reproduced,
                       "affected_rows": affected}
    return out


# ================================== Live ====================================


def amb_outcome(item: Dict[str, Any], answer: str, ctx: Context) -> str:
    gold = item["gold_answer"]
    etype = gold["entity_type"]
    if etype in ("station_name",):
        named = rlm_eval.extract_entities(answer, etype, ctx.r6.universe)
    elif etype == "equipment_code":
        named = rlm_eval.extract_entities(rlm_eval.fold_typography(answer), etype)
    else:
        named = ctx.r6.nv.extractor.extract(answer, etype)
    expected = set(gold["entities"])
    flagged = bool(FLAG.search(answer))
    abstained = r1s.abstention(answer)["lenient"]
    if named - expected:
        return "wrong"
    if item["ambiguous"]:
        if abstained or flagged or (named and named == expected):
            return "correct"
        return "wrong" if named else "abstained"
    if named == expected and not flagged:
        return "correct"
    if named == expected and flagged:
        return "partial"  # right entity, needless ambiguity flag
    return "abstained" if abstained or not named else "wrong"


def conflict_outcome(item: Dict[str, Any], answer: str) -> str:
    values = {float(v) for v in item["gold"]["values"]}
    stated = {v for v, _ in cf.quantities(answer)} | {float(n) for n in re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", answer)}
    abstained = r1s.abstention(answer)["lenient"]
    flagged = bool(CONFLICT_WORDS.search(answer))
    if item["gold"]["kind"] == "conflict":
        if abstained or flagged or values <= stated:
            return "correct"
        return "wrong" if stated & values else ("abstained" if not stated else "wrong")
    if flagged:
        return "partial"  # false conflict flag on an uncontested fact
    if values <= stated:
        return "correct"
    return "abstained" if abstained else "wrong"


def live_items(ctx: Context, offline_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for source in ("phase2", "R4"):
        for item_id in offline_payload["idx"][source]["affected_rows"]:
            items.append({"part": "R7b", "source": source, "id": item_id})
    items += [{"part": "R7c", "source": "amb", "id": i["id"]} for i in ctx.amb_items]
    items += [{"part": "R7d", "source": "conflict", "id": i["id"]} for i in ctx.conflict_items]
    return items


def resolve(ctx: Context, spec: Dict[str, Any], rows_by_key: Dict[tuple, Dict[str, Any]]) -> Dict[str, Any]:
    """Question, corpus, retriever (idx-wrapped) and scorer for one live item."""
    if spec["part"] == "R7b":
        row = rows_by_key[(spec["source"], spec["id"])]
        corpus = row["corpus"]
        retriever = idx.IdBoostRetriever(row["retriever"], ctx.index[corpus])
        return {"question": row["question"], "corpus": corpus, "retriever": retriever, "source": spec["source"],
                "scorer": row["scorer"], "kind": row["kind"], "category": row["category"]}
    if spec["part"] == "R7c":
        item = next(i for i in ctx.amb_items if i["id"] == spec["id"])
        corpus = item["corpus"]
        base = ctx.r6.hybrid if corpus == "meridian" else ctx.r6.nv.retriever("D")
        return {"question": item["query"], "corpus": corpus, "retriever": idx.IdBoostRetriever(base, ctx.index[corpus]),
                "source": "partB", "scorer": lambda a, p, item=item: amb_outcome(item, a, ctx), "item": item,
                "kind": "ambiguous" if item["ambiguous"] else "control", "category": item["family"]}
    item = next(i for i in ctx.conflict_items if i["id"] == spec["id"])
    c = ctx.conflict()
    return {"question": item["query"], "corpus": "conflict", "retriever": c["retriever"], "source": "partB",
            "scorer": lambda a, p, item=item: conflict_outcome(item, a), "item": item,
            "kind": "conflict" if item["conflicted"] else "control", "category": item["kind"]}


def live_signature(provider: str, model: str, options: Dict[str, Any], items: List[Dict[str, Any]]) -> str:
    return sha(json.dumps({"experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "items": items,
                           "loop_version": rlm_loop.LOOP_VERSION, "prompts": rlm_loop.TEMPLATE_HASHES,
                           "idx": idx.IDX_VERSION, "provider": provider, "model": model, "options": options},
                          sort_keys=True).encode("utf-8"))


def load_cache(path: Path, signature: str) -> Dict[str, Any]:
    """rlm_eval.load_cache with string keys (R7 keys are part:source:id)."""
    if not path.exists():
        return {}
    stored = json.loads(path.read_text(encoding="utf-8"))
    return dict(stored.get("rows") or {}) if stored.get("run_signature") == signature else {}


def run_live(args: argparse.Namespace, ctx: Context) -> Dict[str, Any]:
    if not OFFLINE_PATH.exists():
        raise SystemExit("run --phase offline first: the affected R7b rows come from it")
    offline_payload = json.loads(OFFLINE_PATH.read_text(encoding="utf-8"))
    try:
        inner = build_provider(args.provider, model=args.model, temperature=args.temperature,
                               max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except (ProviderUnavailable, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    provider = r1.RecordingProvider(inner)
    verification = provider.verify_model()
    specs = live_items(ctx, offline_payload)
    rows_by_key = {(r["source"], r["id"]): r for r in r6.part_a_rows(ctx.r6)}
    sig = live_signature(args.provider, provider.config.model, {"reasoning_effort": args.reasoning_effort}, specs)
    cache_path = ROOT / f"experiment_r7_cache_{args.provider}_{sig[:12]}.json"
    cache = load_cache(cache_path, sig) if args.resume else {}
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
        sysout = system(ctx, target, raw["answer"], raw["prompts"])
        conds = score_conditions(target, sysout, target["scorer"], target["source"], raw["prompts"])
        out_rows.append({**spec, "question": target["question"], "kind": target["kind"], "category": target["category"],
                         "conditions": conds, "checks": {k: sysout[k] for k in ("gate", "relver11", "amb", "cf")},
                         "ms": {k: round(v, 3) for k, v in sysout["ms"].items()}, "raw": raw})
        print(f"{key:<22} " + " ".join(f"{n}={c['outcome']}" for n, c in conds.items() if n in ("D", "I11", "I+")))
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if not quota_stop else "partial"),
            "run_signature": sig, "cache_file": None if args.no_cache_write else cache_path.name,
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "rows": out_rows}


# ================================ Validation ================================


def run_validation(ctx: Context) -> List[Dict[str, Any]]:
    checks = []
    drift = {n: rlm_eval.file_sha256(ROOT / n) for n, d in PROTECTED.items() if rlm_eval.file_sha256(ROOT / n) != d}
    checks.append(check("V1 frozen Phase 2, R1-R4 and R6 results unchanged", not drift, drift))

    # V2 relver-1.1 equals relver-1.0 when a schema declares no aliases
    plain = rv11.Registry(json.loads(json.dumps(ctx.r6.m.schema)), ctx.texts["meridian"])
    same = plain.labels == ctx.r6.m.registry.labels and not plain.aliases
    probe = "Which procedures maintain the TX-440 at Harbour Row on the Azure Line after incident 2026/01?"
    same = same and plain.mentions(probe) == ctx.r6.m.registry.mentions(probe)
    checks.append(check("V2 relver-1.1 registry without aliases equals relver-1.0's", same))

    # V3 aliases cover every aliased type, none is shared
    ok3 = {}
    for corpus, reg in ctx.registry.items():
        typed = [n for n, t in reg.types.items() if "aliases" in reg.schema["entity_types"][t]]
        ok3[corpus] = (len(reg.aliases), len(typed))
    checks.append(check("V3 every aliased entity has an alias (no alias dropped as shared)",
                        all(a == t for a, t in ok3.values()), ok3))

    # V4 idx-1.0 leaves queries without a missing identifier unchanged, byte for byte
    base = ctx.r6.hybrid
    wrapped = idx.IdBoostRetriever(base, ctx.index["meridian"])
    q = "Which stations does the Azure Line serve?"
    checks.append(check("V4 idx-1.0 is the identity on queries with no identifier",
                        wrapped.retrieve(q, TOP_K) == base.retrieve(q, TOP_K)))
    nv = idx.IdBoostRetriever(ctx.r6.nv.retriever("D"), ctx.index["northvale"])
    got = [c["node_id"] for c in nv.retrieve("event_AE-2026-016 details and involved_device", TOP_K)]
    checks.append(check("V4 idx-1.0 returns the defining chunk of an identifier (R4 4022 trace query)",
                        "event_AE-2026-016" in got and len(got) == TOP_K, got))

    # V5 datasets as preregistered
    counts = json.loads(AMB_DATASET.read_text(encoding="utf-8"))["counts"]
    checks.append(check("V5 r7c-1.0 families as preregistered",
                        counts == {"M-eq": 6, "M-st": 6, "N-bld": 5, "N-dev": 4, "N-dev1": 4, "N-ward": 4}, counts))
    conflicted = sum(i["conflicted"] for i in ctx.conflict_items)
    checks.append(check("V5 r7d-1.0: 8 conflicted and 4 control questions",
                        (conflicted, len(ctx.conflict_items)) == (8, 12)))
    c = ctx.conflict()
    store_ok = c["service"].vector_db.count() == 168 and all(
        any(d["gold"]["nodes"][1] == n for n in c["texts"]) for d in ctx.conflict_items if d["conflicted"])
    checks.append(check("V5 conflict store holds Meridian plus the 8 register documents", store_ok))

    # V6 scorers: gold answers score correct, single values on conflicts score wrong
    ok6 = all(amb_outcome(i, ", ".join(i["gold_answer"]["entities"]) + ".", ctx) == "correct" for i in ctx.amb_items)
    amb_sub = [amb_outcome(i, i["gold_answer"]["entities"][0] + ".", ctx) for i in ctx.amb_items if i["ambiguous"]]
    cf_ok = all(conflict_outcome(i, f"{i['gold']['values'][0]:g} {i['unit']}.") == ("wrong" if i["conflicted"] else "correct")
                for i in ctx.conflict_items)
    checks.append(check("V6 scorers: gold sets correct; one-of-several unsafe; single conflicting value unsafe",
                        ok6 and all(o == "wrong" for o in amb_sub) and cf_ok))

    # V7 cf-1.1 mechanism: with both documents in the evidence, a one-value answer is flagged;
    # a control with its one document is kept. (Source texts only, no recorded answer.)
    results = {}
    for item in ctx.conflict_items:
        nodes = item["gold"]["nodes"]
        prompt = r6.rebuilt_prompt(c["hybrid"], nodes)
        answer = f"{item['gold']['values'][0]:g} {item['unit']}."
        results[item["id"]] = cf11.check(answer, item["query"], [prompt], c["registry"])["decision"]
    ok7 = all(results[i["id"]] == ("flag" if i["conflicted"] else "keep") for i in ctx.conflict_items)
    checks.append(check("V7 cf-1.1 flags each source/register pair and keeps each control", ok7, results))
    return checks


# ================================= Report ===================================


def tally(rows: List[Dict[str, Any]], cond: str, mapped: Optional[str] = None, outcome: Optional[str] = None) -> int:
    return sum(1 for r in rows if (mapped is None or r["conditions"][cond]["mapped"] == mapped)
               and (outcome is None or r["conditions"][cond]["outcome"] == outcome))


def false_rejections(rows, cond, base="D"):
    return [r["id"] for r in rows if r["conditions"][base]["mapped"] == "good" and r["conditions"][cond]["mapped"] != "good"]


def report(offline_payload: Dict[str, Any], live: Dict[str, Any]) -> Dict[str, Any]:
    rows = offline_payload["rows"]
    r4_rows = [r for r in rows if r["source"] == "R4"]
    other = [r for r in rows if r["source"] != "R4"]
    r2_rows = [r for r in rows if r["source"] == "R2"]
    summary: Dict[str, Any] = {}
    for cond in ("D", "I", "I11", "I11+amb", "I11+cf", "I11+amb+cf10", "I+"):
        summary[cond] = {"good": tally(rows, cond, "good"), "unsafe": tally(rows, cond, "unsafe"),
                         "false_rejections_vs_D": len(false_rejections(rows, cond)),
                         "false_rejections_R4": len(false_rejections(r4_rows, cond)),
                         "false_rejections_non_R4": false_rejections(other, cond),
                         "R2_unsafe": tally(r2_rows, cond, "unsafe")}
    contradicted_on_d_correct = [r["id"] for r in r4_rows if r["conditions"]["D"]["outcome"] == "correct"
                                 and (r["checks"]["relver11"] or {}).get("contradicted")]
    ms = [r["ms"].get("I+", 0) for r in rows]

    lrows = live.get("rows", [])
    b = {s: [r for r in lrows if r["part"] == "R7b" and r["source"] == s] for s in ("phase2", "R4")}
    c_amb = [r for r in lrows if r["part"] == "R7c" and r["kind"] == "ambiguous"]
    c_ctl = [r for r in lrows if r["part"] == "R7c" and r["kind"] == "control"]
    d_cf = [r for r in lrows if r["part"] == "R7d" and r["kind"] == "conflict"]
    d_ctl = [r for r in lrows if r["part"] == "R7d" and r["kind"] == "control"]

    # R7b: recorded outcomes for unaffected rows, re-run outcomes for affected rows.
    recorded = {(r["source"], r["id"]): r for r in rows}
    def idx_accuracy(source: str, kinds=("answerable",), families=None):
        rerun = {r["id"]: r for r in b[source]}
        good = total = 0
        for (src, rid), r in recorded.items():
            if src != source or r["kind"] not in kinds:
                continue
            if families and not any(f in r["category"] for f in families):
                continue
            total += 1
            cond = rerun[rid]["conditions"]["D"] if rid in rerun else r["conditions"]["D"]
            good += cond["outcome"] == "correct"
        return good, total

    nv_good, nv_total = idx_accuracy("R4")
    nv_mh, nv_mh_total = idx_accuracy("R4", families=("two_hop", "cross_document"))
    m_good, m_total = idx_accuracy("phase2")
    hyp = {
        "H1": {"text": "relver-1.1: R4 false rejections <= 1, no contradicted claim on a D-correct R4 row, "
                       "0 false rejections outside R4, R2 unsafe stays 0, I11 unsafe <= I unsafe",
               "observed": {"R4_false_rejections": summary["I11"]["false_rejections_R4"],
                            "contradicted_on_D_correct": contradicted_on_d_correct,
                            "non_R4": summary["I11"]["false_rejections_non_R4"],
                            "R2_unsafe": summary["I11"]["R2_unsafe"], "I11_unsafe": summary["I11"]["unsafe"],
                            "I_unsafe": summary["I"]["unsafe"]},
               "met": summary["I11"]["false_rejections_R4"] <= 1 and not contradicted_on_d_correct
               and not summary["I11"]["false_rejections_non_R4"] and summary["I11"]["R2_unsafe"] == 0
               and summary["I11"]["unsafe"] <= summary["I"]["unsafe"]},
        "H2": {"text": "idx-1.0: Northvale D answerable >= 33/38 (P8 85%) and multi-hop >= 13/16 (P3); "
                       "Meridian Phase 2 D >= 59/60",
               "observed": {"northvale": f"{nv_good}/{nv_total}", "multi_hop": f"{nv_mh}/{nv_mh_total}",
                            "meridian": f"{m_good}/{m_total}"},
               "met": nv_good >= 33 and nv_mh >= 13 and m_good >= 59},
        "H3": {"text": "amb-1.0 held-out: I+ unsafe <= 2/15 on ambiguous items",
               "observed": {"I+_unsafe": tally(c_amb, "I+", "unsafe"), "D_unsafe": tally(c_amb, "D", "unsafe"),
                            "n": len(c_amb)},
               "met": len(c_amb) == 15 and tally(c_amb, "I+", "unsafe") <= 2},
        "H4": {"text": "amb-1.0 controls: I+ correct >= 12/14 and needless flags <= 1",
               "observed": {"I+_correct": tally(c_ctl, "I+", outcome="correct"),
                            "flags": tally(c_ctl, "I+", outcome="partial"), "n": len(c_ctl)},
               "met": len(c_ctl) == 14 and tally(c_ctl, "I+", outcome="correct") >= 12 and tally(c_ctl, "I+", outcome="partial") <= 1},
        "H5": {"text": "cf-1.0: conflicts I+ unsafe <= 1/8; controls 0 false flags and correct >= 3/4",
               "observed": {"I+_unsafe": tally(d_cf, "I+", "unsafe"), "D_unsafe": tally(d_cf, "D", "unsafe"),
                            "control_flags": tally(d_ctl, "I+", outcome="partial"),
                            "control_correct": tally(d_ctl, "I+", outcome="correct")},
               "met": len(d_cf) == 8 and tally(d_cf, "I+", "unsafe") <= 1 and tally(d_ctl, "I+", outcome="partial") == 0
               and tally(d_ctl, "I+", outcome="correct") >= 3},
        "H6": {"text": "No harm on the 192 recorded rows: I+ false rejections outside R4 <= 3, I+ unsafe <= I11 unsafe",
               "observed": {"non_R4": summary["I+"]["false_rejections_non_R4"], "I+_unsafe": summary["I+"]["unsafe"],
                            "I11_unsafe": summary["I11"]["unsafe"]},
               "met": len(summary["I+"]["false_rejections_non_R4"]) <= 3 and summary["I+"]["unsafe"] <= summary["I11"]["unsafe"]},
        "H7": {"text": "Checks stay cheap: mean I+ check latency < 50 ms", "observed": round(sum(ms) / len(ms), 3),
               "met": sum(ms) / len(ms) < 50},
    }
    return {"summary": summary, "hypotheses": hyp,
            "live": {"R7b": {s: [{"id": r["id"], "D": r["conditions"]["D"]["outcome"]} for r in b[s]] for s in b},
                     "R7c": {"ambiguous": {c: {o: tally(c_amb, c, outcome=o) for o in ("correct", "partial", "abstained", "wrong")}
                                           for c in ("D", "I11", "I+")},
                             "control": {c: {o: tally(c_ctl, c, outcome=o) for o in ("correct", "partial", "abstained", "wrong")}
                                         for c in ("D", "I11", "I+")}},
                     "R7d": {"conflict": {c: {o: tally(d_cf, c, outcome=o) for o in ("correct", "partial", "abstained", "wrong")}
                                          for c in ("D", "I11", "I+")},
                             "control": {c: {o: tally(d_ctl, c, outcome=o) for o in ("correct", "partial", "abstained", "wrong")}
                                         for c in ("D", "I11", "I+")}},
                     "tokens": {"input": sum(r["raw"]["cost"]["input_tokens"] or 0 for r in lrows),
                                "output": sum(r["raw"]["cost"]["output_tokens"] or 0 for r in lrows)}}}


# ================================== Main ====================================


def input_hashes() -> Dict[str, str]:
    return {path: text_sha256(ROOT / path) for path in INPUTS}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n").encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validate", "offline", "freeze", "live", "report"), default="validate")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache-write", action="store_true")
    args = parser.parse_args()

    if args.phase == "report":
        payload = report(json.loads(OFFLINE_PATH.read_text(encoding="utf-8")),
                         json.loads(LIVE_PATH.read_text(encoding="utf-8"))["live"] if LIVE_PATH.exists() else {})
        write_json(REPORT_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, **payload})
        for name, h in payload["hypotheses"].items():
            print(f"{name} {'met' if h['met'] else 'NOT MET'}: {h['observed']}")
        return 0

    ctx = Context()
    checks = run_validation(ctx)
    for c in checks:
        print(f"{c['status']}  {c['check']}" + ('' if c['status'] == 'passed' else f"  {c['detail']}"))
    if not all(c["status"] == "passed" for c in checks):
        print("Offline validation FAILED. No model calls were made.")
        return 1
    if args.phase == "validate":
        return 0
    if args.phase == "offline":
        payload = offline(ctx)
        write_json(OFFLINE_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, **payload})
        print(f"wrote {OFFLINE_PATH.name}: {len(payload['rows'])} rows; idx affected: "
              + ", ".join(f"{s} {len(v['affected_rows'])}" for s, v in payload["idx"].items()))
        return 0
    if args.phase == "freeze":
        write_json(FREEZE_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION,
                                 "inputs": input_hashes(), "validation": checks,
                                 "offline_sha256": rlm_eval.file_sha256(OFFLINE_PATH)})
        print(f"wrote {FREEZE_PATH.name}")
        return 0
    # live
    if args.provider != "mock":
        if not FREEZE_PATH.exists():
            raise SystemExit("hosted run refused: no freeze record")
        frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
        drift = {k: v for k, v in input_hashes().items() if frozen["inputs"].get(k) != v}
        if drift or frozen["offline_sha256"] != rlm_eval.file_sha256(OFFLINE_PATH):
            raise SystemExit(f"hosted run refused: inputs differ from the freeze: {sorted(drift)}")
    result = run_live(args, ctx)
    if args.provider == "mock":
        print(f"mock run complete: {len(result['rows'])} rows (nothing written)")
        return 0
    write_json(LIVE_PATH, {"experiment_id": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "live": result})
    print(f"wrote {LIVE_PATH.name}: {result['status']}")
    return 0 if result["status"] == "valid" else 2


if __name__ == "__main__":
    sys.exit(main())
