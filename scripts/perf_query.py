"""Query profile: where an answer's time goes outside the model (Stage 15 step 2).

    python scripts/perf_query.py [--repeat 3] [--top-k 5] [--out eval/results/perf_query.json]

Builds the Ashmere Water product evaluation knowledge base with the production embedder,
then answers its 40 questions through app.reasoning.answers with the mock model (which
answers instantly, so the numbers are the product's own cost). Reports p50 / p95 per
stage (retrieval, generation, checks, citations and the rest) for the first pass (cold
caches) and the later passes, and the top functions of a cProfile of one warm pass.
The model's own latency is measured by the product evaluation (docs/EVALUATION.md).
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.llm.providers import MockProvider  # noqa: E402
from app.reasoning import answers  # noqa: E402
from eval.product import product_eval as pe  # noqa: E402


def pct(values, q):
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1) if ordered else None


def one_pass(svc, kb_id, questions, top_k):
    rows = []
    for item in questions:
        trace = answers.Trace("perf")
        req = answers.request_from_settings(get_settings(), question=item["question"], kb_id=kb_id, top_k=top_k)
        out = answers.answer(svc, MockProvider(), req, trace)
        u = out["usage"]
        checks = out["checks"].get("latency_ms") or 0.0
        rows.append(
            {
                "total": out["latency_ms"],
                "retrieval": u["retrieval_ms"],
                "generation": u["generation_ms"],
                "checks": checks,
                "rest": max(0.0, out["latency_ms"] - u["retrieval_ms"] - u["generation_ms"] - checks),
                "retrievals": u["retrieval_calls"],
            }
        )
    return rows


def summary(rows):
    return {k: {"p50": pct([r[k] for r in rows], 0.5), "p95": pct([r[k] for r in rows], 0.95)} for k in rows[0]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "perf_query.json")
    args = parser.parse_args()
    questions = [q for q in json.loads(pe.QUESTIONS.read_text(encoding="utf-8"))["questions"] if "phase" not in q]
    tmp = Path(tempfile.mkdtemp(prefix="perf-query-"))
    svc = pe.build_service(tmp)
    kb_id = svc.create_kb("ashmere", "")["id"]
    pe.ingest(svc, kb_id, sorted((pe.HERE / "corpus").iterdir()))
    svc.embedder.embed(["warm up"])

    cold = one_pass(svc, kb_id, questions, args.top_k)
    warm = []
    for _ in range(max(1, args.repeat - 1)):
        warm += one_pass(svc, kb_id, questions, args.top_k)
    profiler = cProfile.Profile()
    profiler.enable()
    one_pass(svc, kb_id, questions, args.top_k)
    profiler.disable()
    buf = io.StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats("cumulative").print_stats(25)
    top = [line.strip() for line in buf.getvalue().splitlines() if line.strip()[:1].isdigit()][:25]

    out = {
        "questions": len(questions),
        "top_k": args.top_k,
        "cold_first_pass_ms": summary(cold),
        "warm_ms": summary(warm),
        "warm_mean_total_ms": round(statistics.fmean(r["total"] for r in warm), 1),
        "profile_top_cumulative": top,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("cold_first_pass_ms", "warm_ms")}, indent=1))
    print("\n".join(top[:18]))
    print(f"results: {args.out}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
