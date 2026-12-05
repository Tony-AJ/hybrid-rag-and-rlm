"""Measure retrieval latency over a knowledge base built with the real embedder.

Builds a temporary KB from a synthetic 40-page PDF (Stage 8 fixtures), then runs
each query in every mode and prints p50 / p95 / max per mode and per step.

    python scripts/retrieval_latency.py [--pages 40] [--repeat 5] [--no-gc-freeze]
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.ingestion import extraction  # noqa: E402
from app.ingestion.embedding import HuggingFaceEmbedder, KBVectorStore  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402
from app.retrieval.backends import KBBackend  # noqa: E402
from app.retrieval.engine import ENGINE, Request  # noqa: E402
from app.storage.db import Database  # noqa: E402
from app.storage.repos import Repos  # noqa: E402
from tests.doc_fixtures import make_pdf  # noqa: E402

LINES = [
    "Maintenance procedure MP-{n} applies to the TX-{n} traction inverter.",
    "The Azure Line serves Harbour Row Station and Kestrel Green Station.",
    "Service incident 2026/{n} was caused by a TX-{n} fault at Harbour Row Station.",
    "Depot {n} stores spare parts for the signalling equipment of the northern section.",
]
QUERIES = [
    "Which procedures apply to the TX-120 traction inverter?",
    "What caused service incident 2026/72?",
    "Which stations does the Azure Line serve?",
    "Where are spare parts for signalling stored?",
    "Which procedure applies to the TX-201 traction inverter?",
]


def pct(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(len(values) * q))], 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=40)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--no-gc-freeze", dest="gc_freeze", action="store_false")
    args = parser.parse_args()
    settings = get_settings()
    pages = [
        [f"{p} SECTION {p}"] + [line.format(n=p * 10 + i) for i, line in enumerate(LINES * 3)]
        for p in range(1, args.pages + 1)
    ]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Chroma keeps files open on Windows
        svc = IngestionService(
            repos=Repos(Database(f"sqlite:///{Path(tmp, 'app.sqlite3').as_posix()}")),
            vectors=KBVectorStore(str(Path(tmp, "kb"))),
            embedder=HuggingFaceEmbedder(settings.embedding_model, settings.embedding_dim),
            extractor_factory=extraction.RuleExtractor,
            upload_dir=str(Path(tmp, "uploads")),
            max_upload_bytes=50 * 1024 * 1024,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        doc, _job, _dup = svc.upload("handbook.pdf", make_pdf(pages, title="Latency handbook"))
        svc.run_pending()
        doc = svc.document(doc["id"])
        print(f"KB: {doc['chunk_count']} chunks, {doc['entity_count']} entities, {doc['relation_count']} relations")
        backend = KBBackend(svc, doc["kb_id"])
        warm = ENGINE.run(backend, Request("warm up"))
        print("warm-up (builds the cached chunk graph):", warm["timings_ms"]["total"], "ms")
        if args.gc_freeze:  # what app.main does after startup
            gc.collect()
            gc.freeze()
        for mode in ("vector", "graph", "hybrid"):
            totals, steps = [], {}
            for _ in range(args.repeat):
                for query in QUERIES:
                    out = ENGINE.run(backend, Request(query, mode=mode))
                    totals.append(out["timings_ms"]["total"])
                    for step, ms in out["timings_ms"].items():
                        steps.setdefault(step, []).append(ms)
            detail = ", ".join(f"{k} {statistics.median(v):.1f}" for k, v in steps.items() if k != "total")
            p50, p95 = pct(totals, 0.5), pct(totals, 0.95)
            print(f"{mode:6s} n={len(totals)} p50 {p50} ms  p95 {p95} ms  max {max(totals):.1f} ms  ({detail})")


if __name__ == "__main__":
    main()
