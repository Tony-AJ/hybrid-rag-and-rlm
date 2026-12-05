"""Stage 10 regression gate, part 3: the product loop with a live model on Meridian.

The offline gates (tests/test_reasoning_regression.py, tests/test_checks_equivalence.py)
prove the product loop and checks reproduce the research on recorded model outputs.
This script calls the model now: every Meridian query (60) runs through the product
loop (app.reasoning.loop) over the product retrieval engine (NodeStoreRetriever),
then the product checks (app.reasoning.checks.pipeline, schema v1.1), and both the
loop answer and the checked answer are scored with the research scorer
(rlm.evaluate.score_answer). Target: the Phase 2 D accuracy, 60/60.

Model settings default to Phase 2 D: groq openai/gpt-oss-120b, temperature 0,
max_tokens 512, provider-default reasoning effort, loop limits 3/3/top-5, lean grounding.

    python scripts/product_regression.py --live            # run (resumes from the results file)
    python scripts/product_regression.py --live --fresh    # discard recorded rows first
    python scripts/product_regression.py --summary         # print the recorded summary

Meridian is synthetic; private corpora are never sent to a hosted provider.
A daily-quota stop saves every finished row: switch GROQ_API_KEY and rerun.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import benchmark as bench  # noqa: E402
from app.llm import providers  # noqa: E402
from app.reasoning import loop  # noqa: E402
from app.reasoning.checks import pipeline  # noqa: E402
from app.reasoning.retrievers import NodeStoreRetriever  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402

CORPUS = "meridian-transit-v1"
SCHEMA = ROOT / "benchmark_corpora/meridian/robustness/relation_schema_v11.json"
D_CACHE = ROOT / "experiment_architecture_cache_meridian-transit-v1_groq_D_8713432e7d64.json"
OUT = ROOT / "experiment_product_regression_live_groq.json"


def load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def percentile(values: List[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def summarise(rows: Dict[str, Any], d_rows: Dict[str, Any]) -> Dict[str, Any]:
    done = list(rows.values())
    by_cat: Dict[str, Dict[str, int]] = {}
    for r in done:
        cat = by_cat.setdefault(r["category"], {"n": 0, "loop": 0, "final": 0})
        cat["n"] += 1
        cat["loop"] += int(r["loop_score"]["correct"])
        cat["final"] += int(r["final_score"]["correct"])
    lost = sorted(
        (r["id"] for r in done if d_rows.get(str(r["id"]), {}).get("answer_evaluation", {}).get("correct")
         and not r["final_score"]["correct"]),
        key=int,
    )  # fmt: skip
    return {
        "items": len(done),
        "loop_correct": sum(int(r["loop_score"]["correct"]) for r in done),
        "final_correct": sum(int(r["final_score"]["correct"]) for r in done),
        "phase2_d_correct_on_these": sum(
            int(bool(d_rows.get(str(r["id"]), {}).get("answer_evaluation", {}).get("correct"))) for r in done
        ),
        "changed_by_checks": sum(int(r["final_answer"] != r["loop_answer"]) for r in done),
        "check_status": {s: sum(1 for r in done if r["status"] == s) for s in sorted({r["status"] for r in done})},
        "abstained_final": sum(int(r["final_score"]["abstained"]) for r in done),
        "lost_vs_phase2_d": lost,
        "by_category": by_cat,
        "generation_calls": sum(r["usage"]["generation_calls"] for r in done),
        "input_tokens": sum(r["usage"]["input_tokens"] for r in done),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in done),
        "latency_ms_p50": percentile([r["latency_ms"] for r in done], 0.5),
        "latency_ms_p95": percentile([r["latency_ms"] for r in done], 0.95),
        "mean_steps": round(statistics.mean(r["steps"] for r in done), 2) if done else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--live", action="store_true", help="call the model (needs GROQ_API_KEY)")
    parser.add_argument("--summary", action="store_true", help="print the recorded summary only")
    parser.add_argument("--fresh", action="store_true", help="discard recorded rows")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--provider", default="groq", choices=providers.PRODUCT_PROVIDERS)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    d_rows = load(D_CACHE).get("rows", {})
    recorded = {} if args.fresh else load(args.out)
    rows: Dict[str, Any] = recorded.get("rows", {})
    if args.summary or not args.live:
        if not rows:
            print("no recorded rows; run with --live")
            return 1
        print(json.dumps(recorded.get("summary") or summarise(rows, d_rows), indent=2))
        return 0

    corpus = bench.resolve_corpus(CORPUS)
    if CORPUS in rlm_eval.PRIVACY_RESTRICTED_CORPORA:
        raise SystemExit("refusing to send a private corpus to a hosted provider")
    dataset, _ = bench.load_dataset(corpus)
    service = bench.build_service(corpus)
    retriever = NodeStoreRetriever(service)
    graph = service.graph_db.graph
    texts = {str(n): graph.nodes[n].get("text") or "" for n in graph.nodes}
    ctx = pipeline.corpus_context(SCHEMA, texts, retriever)
    universe = rlm_eval.station_universe(service)
    provider = providers.build(
        args.provider, args.model, temperature=0.0, max_tokens=512, reasoning_effort=args.reasoning_effort
    )
    config = {
        "corpus": CORPUS,
        "model": provider.describe(),
        "limits": loop.Limits().record(),
        "loop": loop.LOOP_VERSION,
        "checks": pipeline.CHECKS_VERSION,
        "template_hashes": loop.TEMPLATE_HASHES,
    }
    if recorded.get("config") and recorded["config"]["model"] != config["model"]:
        print("recorded rows used another model configuration; rerun with --fresh")
        return 1
    items = dataset[: args.limit] if args.limit else dataset

    def save(stop: Any = None) -> None:
        summary = summarise(rows, d_rows)
        payload = {"config": config, "summary": summary, "stopped": stop, "rows": rows}
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    for n, item in enumerate(items, 1):
        key = str(item["id"])
        if key in rows:
            continue
        question = str(item["query"])
        started = time.perf_counter()
        try:
            run = loop.run_loop(retriever, provider, question, loop.Limits())
        except (providers.QuotaExhausted, providers.RateLimited) as exc:
            save({"item": key, "error": exc.kind, "message": str(exc)[:300]})
            print(f"\nSTOPPED at item {key}: {exc.kind}. {len(rows)} rows saved to {args.out.name}.")
            print("Switch GROQ_API_KEY (another account) and rerun the same command to resume.")
            return 2
        except providers.LLMError as exc:
            save({"item": key, "error": exc.kind, "message": str(exc)[:300]})
            print(f"\nSTOPPED at item {key}: {exc.kind}: {exc}")
            return 3
        checked = pipeline.run_checks(ctx, run.answer, question, run.prompts)
        latency = (time.perf_counter() - started) * 1000
        rows[key] = {
            "id": item["id"],
            "category": item.get("category", ""),
            "question": question,
            "loop_answer": run.answer,
            "final_answer": checked["final_answer"],
            "status": checked["status"],
            "reason": checked["reason"],
            "loop_score": rlm_eval.score_answer(run.answer, item["gold_answer"], universe, question),
            "final_score": rlm_eval.score_answer(checked["final_answer"], item["gold_answer"], universe, question),
            "stop_reason": run.stop_reason,
            "steps": len([s for s in run.steps if isinstance(s.get("step"), int)]),
            "evidence": run.evidence_ids,
            "usage": run.usage(),
            "latency_ms": round(latency, 1),
        }
        save()
        mark = "ok " if rows[key]["final_score"]["correct"] else "BAD"
        print(f"[{n:02d}/{len(items)}] {mark} id={key} status={checked['status']} {latency / 1000:.1f}s", flush=True)

    save()
    print(json.dumps(summarise(rows, d_rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
