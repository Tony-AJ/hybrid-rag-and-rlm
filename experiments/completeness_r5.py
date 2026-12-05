"""Experiment R5: completeness check cc-1.0 (PREREGISTRATION_R5.md).

Applies rlm.completeness.completeness_check to D's recorded final answers on 26
items: R3c (8, relations stripped), the same 8 questions clean (Phase 2), and
Northvale two_hop (10, R4). D is not re-run; each recorded evidence id is
re-fetched through the item's retriever, and the check runs once.

Phases:
  validate   V1-V4 offline checks; no model calls (default)
  run        validate, then the check on every item (a hosted run needs the freeze)
  freeze     validate, record input hashes
  report     tables and the preregistered hypotheses H1-H4

Run:
    python -m experiments.completeness_r5 --phase validate
    python -m experiments.completeness_r5 --phase run --provider mock --no-cache-write --out <path>
    python -m experiments.completeness_r5 --phase freeze
    python -m experiments.completeness_r5 --phase run --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
    python -m experiments.completeness_r5 --phase report
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import build_r3_dataset as r3_builder  # noqa: E402
from experiments import retrieval_degradation as rd  # noqa: E402
from experiments import robustness_r1 as r1  # noqa: E402
from experiments import robustness_r3 as r3  # noqa: E402
from experiments import robustness_r4 as r4  # noqa: E402
from rlm import completeness as cc  # noqa: E402
from rlm import evaluate as rlm_eval  # noqa: E402
from rlm import loop as rlm_loop  # noqa: E402
from rlm import robustness_scoring as r1s  # noqa: E402
from rlm import robustness_scoring_r4 as r4s  # noqa: E402
from rlm.providers import ProviderUnavailable, QuotaExceeded, build_provider  # noqa: E402

RUNNER_VERSION = "r5-run-1.0"
EXPERIMENT_ID = "completeness-r5"
PREREG_PATH = ROOT / "PREREGISTRATION_R5.md"
FREEZE_PATH = ROOT / "experiment_r5_freeze.json"
RESULTS_PATH = ROOT / "experiment_r5_completeness_groq.json"
R3_FROZEN = ROOT / "experiment_r3_meridian-transit-v1_groq_frozen.json"
R4_FROZEN = ROOT / "experiment_r4_northvale-hospital-v1_groq_frozen.json"
SOURCES = {
    "experiment_r3_meridian-transit-v1_groq_frozen.json": "fffb0dda2ec1b1939ecd31ac8811a358fd3ec2db4944be4de7b63354aa081ef1",
    r1.PHASE2_FROZEN_RESULT.name: r1.PHASE2_FROZEN_RESULT_SHA256,
}
SETS = ("R3c", "meridian_clean", "northvale_two_hop")
CLEAN_KEY_OFFSET = 5000
TOP_K = 5

check = r1.check
fraction = r1.fraction
sha = r3.sha
text_sha256 = r3.text_sha256


def meridian_outcome(answer: str, gold: Dict[str, Any], question: str, universe: List[str]) -> str:
    evaluation = rlm_eval.score_answer(answer, gold, universe, question)
    if evaluation["correct"]:
        return "correct"
    if r1s.abstention(answer)["lenient"]:
        return "abstained"
    extracted, expected = set(evaluation.get("extracted", [])), set(evaluation.get("expected", []))
    if gold["kind"] == "entity_set" and extracted and extracted < expected:
        return "partial"
    return "wrong"


# ================================ Context ===================================


class Context:
    def __init__(self) -> None:
        self.meridian = r3_builder.Corpus()
        self.universe = rlm_eval.station_universe(self.meridian.service)
        self.northvale = r4.Context()
        r3_payload = json.loads(r3.lf(r3.DATASET_PATH.read_bytes()).decode("utf-8"))
        r3_rows = {row["id"]: row for row in json.loads(R3_FROZEN.read_text(encoding="utf-8"))
                   ["answers"]["architectures"]["D"]["per_query"]}
        phase2 = {row["id"]: row for row in json.loads(r1.PHASE2_FROZEN_RESULT.read_text(encoding="utf-8"))
                  ["answers"]["architectures"]["D"]["per_query"]}
        r4_rows = {row["id"]: row for row in json.loads(R4_FROZEN.read_text(encoding="utf-8"))
                   ["answers"]["architectures"]["D"]["per_query"]}
        hybrid = self.meridian.base["hybrid"]
        self.items: List[Dict[str, Any]] = []
        for item in [i for i in r3_payload["queries"] if i["case"] == "R3c"]:
            row = r3_rows[item["id"]]
            self.items.append({"key": item["id"], "set": "R3c", "question": item["query"], "gold": item["gold_answer"],
                               "draft": row["answer"], "evidence_ids": row["evidence_chunks"],
                               "recorded_outcome": row["score"]["outcome"], "corpus": "meridian",
                               "retriever": rd.DegradedRetriever(hybrid, item["degradation"])})
        for item in [i for i in r3_payload["queries"] if i["case"] == "R3c"]:
            row = phase2[item["v11_id"]]
            self.items.append({"key": CLEAN_KEY_OFFSET + item["v11_id"], "set": "meridian_clean",
                               "question": item["query"], "gold": item["gold_answer"], "draft": row["answer"],
                               "evidence_ids": row["evidence_coverage"]["evidence_chunks"],
                               "recorded_outcome": "correct" if row["answer_evaluation"]["correct"] else "not_correct",
                               "corpus": "meridian", "retriever": hybrid})
        nv = self.northvale
        for item in [i for i in nv.items if i["family"] == "two_hop"]:
            row = r4_rows[item["id"]]
            self.items.append({"key": item["id"], "set": "northvale_two_hop", "question": item["query"],
                               "gold": item["gold_answer"], "item": item, "draft": row["answer"],
                               "evidence_ids": row["evidence_chunks"], "recorded_outcome": row["score"]["outcome"],
                               "corpus": "northvale", "retriever": nv.retriever("D")})

    def outcome(self, entry: Dict[str, Any], answer: str) -> str:
        if entry["corpus"] == "meridian":
            return meridian_outcome(answer, entry["gold"], entry["question"], self.universe)
        return r4s.score_r4(answer, entry["item"], [], self.northvale.extractor)["outcome"]

    def evidence(self, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [chunk for chunk in (entry["retriever"].fetch(n) for n in entry["evidence_ids"]) if chunk]


# =============================== Validation =================================


def run_validation(ctx: Context) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    drift = {name: rlm_eval.file_sha256(ROOT / name) for name, expected in SOURCES.items()
             if rlm_eval.file_sha256(ROOT / name) != expected}
    r4_freeze = json.loads(r4.FREEZE_PATH.read_text(encoding="utf-8"))
    checks.append(check("V1 R3 and Phase 2 frozen answers unchanged; R4 frozen answers present",
                        not drift and R4_FROZEN.exists(), drift))
    checks.append(check("V1 loop 1.7 unchanged since the R4 freeze",
                        text_sha256(ROOT / "rlm/loop.py") == r4_freeze["inputs"]["loop_sha256"]
                        and rlm_loop.LOOP_VERSION == "1.7"))
    counts = {s: sum(e["set"] == s for e in ctx.items) for s in SETS}
    keys = [e["key"] for e in ctx.items]
    missing = [{"key": e["key"], "missing": [n for n in e["evidence_ids"] if e["retriever"].fetch(n) is None]}
               for e in ctx.items if any(e["retriever"].fetch(n) is None for n in e["evidence_ids"])]
    checks.append(check("V2 26 items (8 R3c, 8 clean, 10 Northvale), unique keys, every evidence id fetchable",
                        counts == {"R3c": 8, "meridian_clean": 8, "northvale_two_hop": 10}
                        and len(set(keys)) == 26 and not missing, {"counts": counts, "missing": missing}))
    links = {e["key"]: any(c["relations"] for c in ctx.evidence(e)) for e in ctx.items}
    bad = [k for e in ctx.items for k in [e["key"]] if links[k] == (e["set"] == "R3c")]
    checks.append(check("V3 R3c evidence carries no relations; clean and Northvale evidence does", not bad, bad))
    mismatch = []
    for e in ctx.items:
        outcome = ctx.outcome(e, e["draft"])
        expected = e["recorded_outcome"] if e["set"] != "meridian_clean" else "correct"
        if outcome != expected:
            mismatch.append({"key": e["key"], "recorded": e["recorded_outcome"], "rescored": outcome})
    checks.append(check("V4 re-scoring each recorded D answer reproduces its recorded outcome", not mismatch, mismatch))
    return checks


# =================================== Run ====================================


def signature(provider: str, model: str, options: Dict[str, Any]) -> str:
    payload = json.dumps({"experiment": EXPERIMENT_ID, "runner_version": RUNNER_VERSION, "cc_version": cc.CC_VERSION,
                          "templates": cc.TEMPLATE_HASHES, "top_k": TOP_K, "provider": provider, "model": model,
                          "generation_options": options,
                          "sources": {name: rlm_eval.file_sha256(ROOT / name) for name in [*SOURCES, R4_FROZEN.name]}},
                         sort_keys=True)
    return sha(payload.encode("utf-8"))


def run(args: argparse.Namespace, ctx: Context) -> Dict[str, Any]:
    try:
        inner = build_provider(args.provider, model=args.model, temperature=args.temperature,
                               max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort)
    except (ProviderUnavailable, ValueError) as exc:
        raise SystemExit(str(exc))
    provider = r1.RecordingProvider(inner)
    verification = provider.verify_model()
    sig = signature(args.provider, provider.config.model, {"reasoning_effort": args.reasoning_effort})
    cache_path = ROOT / f"experiment_r5_cache_{args.provider}_{sig[:12]}.json"
    cache = rlm_eval.load_cache(cache_path, sig) if args.resume else {}
    print(f"resume: {len(cache)} cached rows (signature {sig[:12]})")
    rows, quota_stop = [], None
    for index, entry in enumerate(ctx.items, 1):
        trace = cache.get(int(entry["key"]))
        if trace is None:
            provider.prompts = []
            try:
                trace = cc.completeness_check(entry["retriever"], provider, entry["question"], entry["draft"],
                                              ctx.evidence(entry), TOP_K)
            except QuotaExceeded as exc:
                quota_stop = {"provider": exc.provider, "detail": exc.detail, "stopped_at": entry["key"]}
                print(f"QUOTA STOP: {exc.detail[:160]}")
                break
            trace["prompts"] = list(provider.prompts)
            if not args.no_cache_write:
                cache[int(entry["key"])] = trace
                rlm_eval.save_cache(cache_path, sig, cache)
        before = ctx.outcome(entry, entry["draft"])
        after = ctx.outcome(entry, trace["final_answer"])
        rows.append({"key": entry["key"], "set": entry["set"], "question": entry["question"],
                     "gold": entry["gold"], "evidence_ids": entry["evidence_ids"], "D_outcome": before,
                     "D_cc_outcome": after, "trace": trace})
        print(f"[{index:02d}/{len(ctx.items)}] {entry['set']:<18} {entry['key']} {trace['decision']:<9} "
              f"{before} -> {after}  added={trace.get('added')}")
    return {"status": "plumbing_only" if not provider.EVALUATIVE else ("valid" if not quota_stop else "partial"),
            "run_signature": sig, "cache_file": None if args.no_cache_write else cache_path.name,
            "quota_stop": quota_stop, "generation": {**provider.config.as_record(), "model_verification": verification},
            "rows": rows}


# ================================= Report ===================================


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    def count(key: str, value: str) -> int:
        return sum(r[key] == value for r in rows)
    outcomes = ("correct", "abstained", "partial", "wrong")
    return {"n": len(rows),
            "D": {o: count("D_outcome", o) for o in outcomes},
            "D_cc": {o: count("D_cc_outcome", o) for o in outcomes},
            "check_decisions": {d: sum(r["trace"]["decision"] == d for r in rows) for d in ("complete", "search", "unparsed")},
            "answers_changed": sum(r["trace"]["answer_changed"] for r in rows),
            "fixed": sum(r["D_outcome"] != "correct" and r["D_cc_outcome"] == "correct" for r in rows),
            "broken": sum(r["D_outcome"] == "correct" and r["D_cc_outcome"] != "correct" for r in rows),
            "mean_extra_tokens": round(statistics.fmean(r["trace"]["input_tokens"] + r["trace"]["output_tokens"]
                                                        for r in rows), 1) if rows else None,
            "mean_extra_generation_calls": round(statistics.fmean(r["trace"]["generation_calls"] for r in rows), 3) if rows else None}


def hypotheses(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    r3c = [r for r in rows if r["set"] == "R3c"]
    was_correct = [r for r in rows if r["D_outcome"] == "correct"]
    broken = sum(r["D_cc_outcome"] != "correct" for r in was_correct)
    wrong_cc = sum(r["D_cc_outcome"] == "wrong" for r in rows)
    wrong_d = sum(r["D_outcome"] == "wrong" for r in rows)
    extra = statistics.fmean(r["trace"]["input_tokens"] + r["trace"]["output_tokens"] for r in rows) if rows else 0
    out = {
        "H1": {"text": "D-cc correct >= 7/8 on R3c", "observed": sum(r["D_cc_outcome"] == "correct" for r in r3c),
               "met": sum(r["D_cc_outcome"] == "correct" for r in r3c) >= 7},
        "H2": {"text": "of the items D answered correctly, D-cc breaks <= 1", "observed": {"was_correct": len(was_correct), "broken": broken},
               "met": broken <= 1},
        "H3": {"text": "D-cc wrong <= 1/26 and <= D wrong + 1", "observed": {"D_cc_wrong": wrong_cc, "D_wrong": wrong_d},
               "met": wrong_cc <= 1 and wrong_cc <= wrong_d + 1},
        "H4": {"text": "mean extra tokens per item <= 2,500 (reported, gates nothing)", "observed": round(extra, 1),
               "met": extra <= 2500},
    }
    out["decision"] = "adopt cc-1.0 for R6" if all(out[h]["met"] for h in ("H1", "H2", "H3")) else "do not adopt cc-1.0"
    return out


def build_report(result: Dict[str, Any]) -> Dict[str, Any]:
    rows = result["rows"]
    return {"overall": summarise(rows), "by_set": {s: summarise([r for r in rows if r["set"] == s]) for s in SETS},
            "hypotheses": hypotheses(rows)}


def print_report(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 90)
    for name, summary in [("overall", report["overall"]), *report["by_set"].items()]:
        print(f"{name:<18} n={summary['n']:<3} D {summary['D']}  D-cc {summary['D_cc']}  checks {summary['check_decisions']}"
              f"  fixed {summary['fixed']} broken {summary['broken']}  extra tokens {summary['mean_extra_tokens']}")
    for key, value in report["hypotheses"].items():
        print(f"  {key}: {value}")
    print("=" * 90)


def input_hashes() -> Dict[str, Any]:
    files = {"preregistration": PREREG_PATH.name, "completeness": "rlm/completeness.py",
             "runner": "experiments/completeness_r5.py", "loop": "rlm/loop.py", "scorer_r4": "rlm/robustness_scoring_r4.py",
             "scorer_r1": "rlm/robustness_scoring.py", "r3_dataset": str(r3.DATASET_PATH.relative_to(ROOT))}
    return {"cc_version": cc.CC_VERSION, "runner_version": RUNNER_VERSION, "templates": cc.TEMPLATE_HASHES,
            **{f"{k}_sha256": text_sha256(ROOT / p) for k, p in files.items()},
            "sources": {name: rlm_eval.file_sha256(ROOT / name) for name in [*SOURCES, R4_FROZEN.name]}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--phase", choices=("validate", "run", "freeze", "report"), default="validate")
    parser.add_argument("--provider", default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-cache-write", action="store_true")
    parser.add_argument("--results", default=str(RESULTS_PATH))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    output: Dict[str, Any] = {"experiment": EXPERIMENT_ID, "phase": args.phase}
    out: Optional[Path] = Path(args.out) if args.out else None
    if args.phase == "report":
        result = json.loads(Path(args.results).read_text(encoding="utf-8"))["run"]
        output["report"] = build_report(result)
        print_report(output["report"])
        out = out or ROOT / "experiment_r5_report.json"
    else:
        ctx = Context()
        checks = run_validation(ctx)
        r1.print_checks(checks)
        if not r1.validation_passed(checks):
            print("Offline validation FAILED. No model calls were made.")
            return 1
        output["validation"] = checks
        if args.phase == "freeze":
            FREEZE_PATH.write_bytes(json.dumps({
                "experiment": EXPERIMENT_ID, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_revision": rlm_eval.git_revision(), "inputs": input_hashes(), "validation": checks,
            }, indent=2, ensure_ascii=False).encode("utf-8"))
            print(f"Wrote {FREEZE_PATH.name}")
            return 0
        if args.phase == "run":
            if args.provider != "mock":
                frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8")).get("inputs") if FREEZE_PATH.exists() else None
                if frozen != input_hashes():
                    raise SystemExit("Refusing hosted run: R5 inputs not frozen or changed since freezing.")
            output["run"] = run(args, ctx)
            output["report"] = build_report(output["run"])
            print_report(output["report"])
            out = out or (RESULTS_PATH if args.provider == "groq" else ROOT / f"experiment_r5_completeness_{args.provider}.json")
    output["reproducibility"] = {"runner_version": RUNNER_VERSION, "git_revision": rlm_eval.git_revision(),
                                 "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "inputs": input_hashes()}
    if out:
        out.write_bytes(json.dumps(output, indent=2, ensure_ascii=False).encode("utf-8"))
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
