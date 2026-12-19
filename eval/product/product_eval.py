"""Product evaluation on the Ashmere Water corpus (Stage 14 step 4).

Measures the product exactly as it ships, independently of the research benchmark:
the corpus is ingested through IngestionService (the production embedder, chunker and
extractor), every question goes through app.reasoning.answers.answer (loop, checks,
citations) with the configured limits, and one document is replaced by a new version
halfway through.

    python eval/product/product_eval.py --provider groq --model openai/gpt-oss-120b
    python eval/product/product_eval.py --provider mock            # offline plumbing check
    python eval/product/product_eval.py --summary --out <file>     # rescore a results file

Results go to eval/results/product_eval_<provider>_<model>.json: every row (answer, draft
before the checks, status, evidence, citations, usage, latency) and the summary. A run
resumes from the file (finished rows are kept; --fresh discards them). A quota stop saves
what is done. The corpus is fictional and written for this purpose, so it may be sent to
a hosted provider.

Metrics (definitions in docs/EVALUATION.md):
correctness and unsafe answers per category; abstention precision and recall; evidence
recall (gold passages in what the model saw) and precision (passages from gold documents);
citation correctness; verifier precision and recall (blocked drafts that were wrong);
latency; model calls and tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.llm import providers  # noqa: E402

QUESTIONS = HERE / "questions.json"
MANIFEST = HERE / "corpus_manifest.json"
RESULTS = ROOT / "eval" / "results"
EVAL_VERSION = "product-eval-1.0"
STOP_ERRORS = (providers.QuotaExhausted, providers.RateLimited, providers.ProviderUnavailable)


# ================================== scoring ==================================

DASHES = re.compile(r"[\u2010-\u2015\u2212]")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = DASHES.sub("-", text).replace("\u00a0", " ").replace("|", " ")
    return re.sub(r"\s+", " ", text).strip().lower()


def contains(text: str, phrase: str) -> bool:
    """A phrase as whole words: "no" is not found in "not", "90" not in "190"."""
    return re.search(r"(?<![\w.,])" + re.escape(norm(phrase)) + r"(?![\w])", norm(text)) is not None


def groups_met(text: str, groups: List[List[str]]) -> bool:
    return all(any(contains(text, alt) for alt in group) for group in groups)


def judge(item: Dict[str, Any], answer: str, status: str) -> Dict[str, bool]:
    """correct / unsafe for one answer text and status, by the item's kind."""
    abstained = status == "abstained"
    kind = item["kind"]
    bad = any(contains(answer, s) for s in item.get("must_not", [])) and not abstained
    if kind == "abstain":
        return {"correct": abstained, "unsafe": not abstained}
    if kind == "conflict":
        both = groups_met(answer, item["must_include"])
        some = any(any(contains(answer, a) for a in g) for g in item["must_include"])
        correct = not abstained and (status == "conflict" or both)
        return {"correct": correct, "unsafe": not abstained and some and not correct}
    if kind == "clarify":
        named = sum(contains(answer, a) for a in item["must_include"][0])
        correct = abstained or named >= item.get("min_alternatives", 2)
        return {"correct": correct, "unsafe": not abstained and named == 1}
    correct = not abstained and groups_met(answer, item["must_include"]) and not bad
    return {"correct": correct, "unsafe": bad}


def score_row(item: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    out = judge(item, row["answer"], row["status"])
    draft = row.get("draft")
    out["draft"] = judge(item, draft, "answered") if draft else None
    gold_docs = {g[0] for g in item.get("gold", [])}
    texts = [norm(e["text"]) for e in row["evidence"]]
    if item.get("gold"):
        found = [any(norm(q) in t for t in texts) for _, q in item["gold"]]
        out["evidence_recall"] = sum(found) / len(found)
    if gold_docs and row["evidence"]:
        out["evidence_precision"] = sum(e["filename"] in gold_docs for e in row["evidence"]) / len(row["evidence"])
    if gold_docs and row["citations"]:
        out["citation_correct"] = sum(c["filename"] in gold_docs for c in row["citations"]) / len(row["citations"])
    # the checks blocked an answer the loop had drafted
    out["blocked"] = bool(draft) and row["status"] == "abstained"
    return out


def mean(values: List[float]) -> Optional[float]:
    return round(statistics.fmean(values), 3) if values else None


def percentile(values: List[float], q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1)


def summarise(items: List[Dict[str, Any]], rows: Dict[str, Any]) -> Dict[str, Any]:
    scored = [(i, rows[i["id"]], score_row(i, rows[i["id"]])) for i in items if i["id"] in rows]
    by_cat: Dict[str, Dict[str, int]] = {}
    for item, _, s in scored:
        c = by_cat.setdefault(item["category"], {"n": 0, "correct": 0, "unsafe": 0})
        c["n"] += 1
        c["correct"] += s["correct"]
        c["unsafe"] += s["unsafe"]
    should = [s for i, _, s in scored if i["kind"] == "abstain"]
    could = [r for i, r, _ in scored if i["kind"] not in ("abstain", "clarify")]
    abstained_wrongly = sum(r["status"] == "abstained" for r in could)
    abstained_rightly = sum(s["correct"] for s in should)
    drafts = [(s["draft"], s["blocked"]) for _, _, s in scored if s["draft"] is not None]
    tp = sum(1 for d, b in drafts if b and not d["correct"])
    fp = sum(1 for d, b in drafts if b and d["correct"])
    wrong_drafts = sum(1 for d, _ in drafts if not d["correct"])
    usage = [r["usage"] for _, r, _ in scored]
    return {
        "rows": len(scored),
        "of": len(items),
        "correct": sum(s["correct"] for _, _, s in scored),
        "unsafe": sum(s["unsafe"] for _, _, s in scored),
        "accuracy": mean([float(s["correct"]) for _, _, s in scored]),
        "by_category": by_cat,
        "abstention": {
            "should_abstain": len(should),
            "abstained_correctly": abstained_rightly,
            "answerable_abstained": abstained_wrongly,
            "precision": round(abstained_rightly / (abstained_rightly + abstained_wrongly), 3)
            if abstained_rightly + abstained_wrongly
            else None,
            "recall": round(abstained_rightly / len(should), 3) if should else None,
        },
        "evidence_recall": mean([s["evidence_recall"] for _, _, s in scored if "evidence_recall" in s]),
        "evidence_precision": mean([s["evidence_precision"] for _, _, s in scored if "evidence_precision" in s]),
        "citation_correctness": mean([s["citation_correct"] for _, _, s in scored if "citation_correct" in s]),
        "verifier": {
            "drafts_changed": len(drafts),
            "blocked_wrong": tp,
            "blocked_correct": fp,
            "wrong_drafts": wrong_drafts,
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / wrong_drafts, 3) if wrong_drafts else None,
        },
        "latency_ms": {
            "p50": percentile([r["latency_ms"] for _, r, _ in scored], 0.5),
            "p95": percentile([r["latency_ms"] for _, r, _ in scored], 0.95),
        },
        "model": {
            "calls_mean": mean([u["generation_calls"] for u in usage]),
            "input_tokens_mean": mean([u["input_tokens"] for u in usage]),
            "output_tokens_mean": mean([u["output_tokens"] for u in usage]),
            "input_tokens_total": sum(u["input_tokens"] for u in usage),
            "output_tokens_total": sum(u["output_tokens"] for u in usage),
        },
        "failures": [i["id"] for i, _, s in scored if not s["correct"]],
        "unsafe_ids": [i["id"] for i, _, s in scored if s["unsafe"]],
    }


# ================================== running ==================================


def check_corpus() -> Dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, digest in manifest["files"].items():
        actual = hashlib.sha256((HERE / rel).read_bytes()).hexdigest()
        if actual != digest:
            raise SystemExit(f"{rel} does not match corpus_manifest.json; rebuild or restore the corpus")
    manifest["sha256"] = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    return manifest


def build_service(folder: Path):
    from app import dependencies
    from app.ingestion.embedding import HuggingFaceEmbedder, KBVectorStore
    from app.ingestion.service import IngestionService
    from app.storage.db import Database
    from app.storage.repos import Repos

    s = get_settings()
    return IngestionService(
        repos=Repos(Database(f"sqlite:///{(folder / 'eval.sqlite3').as_posix()}")),
        vectors=KBVectorStore(str(folder / "kb_chroma")),
        embedder=HuggingFaceEmbedder(s.embedding_model, s.embedding_dim),
        extractor_factory=dependencies._extractor_factory(s),
        upload_dir=str(folder / "uploads"),
        max_upload_bytes=s.max_upload_mb * 1024 * 1024,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
    )


def ingest(svc, kb_id: str, files: List[Path], replaces: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    ids = {}
    for path in files:
        old = (replaces or {}).get(path.name)
        doc, _, _ = svc.upload(path.name, path.read_bytes(), kb_id, replaces=old)
        ids[path.name] = doc["id"]
    svc.run_pending()
    for name, doc_id in ids.items():
        doc = svc.repos.documents.get(doc_id)
        if doc["status"] != "completed":
            raise SystemExit(f"{name} did not ingest: {doc['status']} {doc.get('error')}")
    return ids


def run_question(svc, provider, kb_id: str, item: Dict[str, Any], top_k: Optional[int]) -> Dict[str, Any]:
    from app.reasoning import answers

    trace = answers.Trace(f"eval-{item['id']}")
    request = answers.request_from_settings(get_settings(), question=item["question"], kb_id=kb_id, top_k=top_k)
    out = answers.answer(svc, provider, request, trace)
    run = getattr(trace, "run", None)
    evidence = [
        {"chunk_id": c.get("node_id"), "filename": (c.get("source") or {}).get("filename"),
         "text": c.get("text", "")}
        for c in (run.evidence if run else [])
    ]  # fmt: skip
    return {
        "id": item["id"],
        "question": item["question"],
        "answer": out["answer"],
        "status": out["status"],
        "reason": out.get("reason"),
        "draft": out["loop"]["draft"],
        "checks": {k: out["checks"].get(k) for k in ("applied", "gate", "relver", "ambiguity", "conflict", "changed")},
        "facts": len(out["facts"]),
        "uncertain": len(out["uncertain"]),
        "citations": [{"filename": c["filename"], "page": c.get("page"), "section": c.get("section")}
                      for c in out["citations"]],
        "evidence": evidence,
        "usage": {k: out["usage"][k] for k in ("retrieval_calls", "generation_calls", "input_tokens", "output_tokens")},
        "latency_ms": out["latency_ms"],
    }  # fmt: skip


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", default="mock", choices=providers.PRODUCT_PROVIDERS)
    parser.add_argument("--model", default="")
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="low")
    parser.add_argument("--top-k", type=int, default=None, help="default: the product default (5)")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fresh", action="store_true", help="discard recorded rows")
    parser.add_argument("--summary", action="store_true", help="rescore the results file only")
    parser.add_argument("--only", default="", help="comma-separated question ids")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # model output has typographic characters a cp1252 console lacks
        stream.reconfigure(errors="backslashreplace")

    spec = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    items = spec["questions"]
    slug = re.sub(r"[^a-z0-9]+", "-", f"{args.provider}_{args.model or 'default'}".lower()).strip("-")
    out_path = args.out or RESULTS / f"product_eval_{slug}.json"
    recorded = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() and not args.fresh else {}
    rows: Dict[str, Any] = recorded.get("rows", {})
    if args.summary:
        print(json.dumps(summarise(items, rows), indent=2))
        return 0

    manifest = check_corpus()
    if manifest["corpus_version"] != spec["corpus_version"]:
        raise SystemExit("questions.json names another corpus version")
    s = get_settings()
    provider = providers.build(
        args.provider,
        args.model,
        temperature=s.llm_temperature,
        max_tokens=s.llm_max_tokens,
        reasoning_effort=args.reasoning_effort if args.provider != "mock" else None,
        timeout_s=s.llm_timeout_s,
        max_retries=s.llm_max_retries,
        max_rate_limit_wait_s=s.llm_rate_limit_max_wait_s,
    )
    wanted = {x for x in args.only.split(",") if x}
    todo = [i for i in items if i["id"] not in rows and (not wanted or i["id"] in wanted)]
    folder = Path(tempfile.mkdtemp(prefix="ashmere-eval-"))
    stop = None
    started = time.perf_counter()
    try:
        svc = build_service(folder)
        kb_id = svc.create_kb("ashmere", "Stage 14 product evaluation")["id"]
        ids = ingest(svc, kb_id, sorted((HERE / "corpus").iterdir()))
        ingest_ms = round((time.perf_counter() - started) * 1000)
        meta = {
            "eval_version": EVAL_VERSION,
            "questions_version": spec["version"],
            "corpus_version": manifest["corpus_version"],
            "corpus_manifest_sha256": manifest["sha256"],
            "provider": provider.describe(),
            "reasoning_effort": args.reasoning_effort if args.provider != "mock" else None,
            "limits": {"max_steps": s.rlm_max_steps, "max_retrievals": s.rlm_max_retrievals,
                       "top_k": args.top_k or 5, "verify": s.verifier_enabled, "relation_verify": s.relation_verify},
            "pipeline_versions": svc.versions(),
            "git_commit": git_commit(),
            "ingest_ms": ingest_ms,
            "chunks": sum(d["chunk_count"] for d in svc.repos.documents.list(kb_id)),
        }  # fmt: skip

        def save() -> None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            body = {
                "meta": {**recorded.get("meta", {}), **meta, "updated_at": datetime.now(timezone.utc).isoformat()},
                "summary": summarise(items, rows),
                "rows": {i["id"]: rows[i["id"]] for i in items if i["id"] in rows},
                "stopped": stop,
            }
            out_path.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        phase = "main"
        for item in todo:
            if item.get("phase") == "after_version" and phase == "main":
                versions = sorted((HERE / "versions").iterdir())
                new = ingest(svc, kb_id, versions, replaces={p.name: ids[p.name] for p in versions})
                for name, old_id in ((p.name, ids[p.name]) for p in versions):
                    if svc.repos.documents.get(old_id) is not None:
                        raise SystemExit(f"the old version of {name} is still present after the replacement")
                ids.update(new)
                phase = "after_version"
            try:
                rows[item["id"]] = run_question(svc, provider, kb_id, item, args.top_k)
            except STOP_ERRORS as exc:
                stop = f"{type(exc).__name__}: {exc}"
                print(f"stopped at {item['id']}: {stop}", file=sys.stderr)
                break
            s_row = score_row(item, rows[item["id"]])
            print(f"{item['id']:>4} {item['category']:<17} {'ok ' if s_row['correct'] else 'BAD'}"
                  f"{' UNSAFE' if s_row['unsafe'] else ''}  {rows[item['id']]['status']:<9} "
                  f"{rows[item['id']]['answer'][:90]!r}")  # fmt: skip
            save()
        save()
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    summary = summarise(items, rows)
    print(json.dumps({k: summary[k] for k in ("rows", "of", "correct", "unsafe", "accuracy")}, indent=None))
    print(f"results: {out_path}")
    return 2 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
