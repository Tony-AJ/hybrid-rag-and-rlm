"""Ingestion profile with the production embedder and extractor (Stage 15 step 1).

    python scripts/perf_ingest.py [--pages 10,50,200] [--out eval/results/perf_ingest.json]

For each size, a synthetic PDF (numbered sections, prose, identifiers, a column table
per page) is uploaded to a fresh knowledge base and ingested; the job's own step
timings are reported with pages and chunks per second and the process's peak memory.
Each document is then re-ingested with force=true to measure what vector reuse saves,
and a DOCX and a Markdown file of the largest size show the other parsers.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion import extraction  # noqa: E402
from app.ingestion.embedding import HuggingFaceEmbedder, KBVectorStore  # noqa: E402
from app.ingestion.service import IngestionService  # noqa: E402
from app.storage.db import Database  # noqa: E402
from app.storage.repos import Repos  # noqa: E402
from tests.doc_fixtures import make_docx, make_pdf  # noqa: E402

PROC = psutil.Process()


def page_lines(p: int):
    return [
        f"{p}. Station {p} operations",
        f"Station {p} is served by pump P-{100 + p} and is inspected every {p % 12 + 1} months.",
        f"Maintenance procedure WP-{p % 40} applies to the HX-{p % 9 + 1}0 pump at Station {p}.",
        f"The station lead for Station {p} reviews the logbook each week and reports to the district office.",
        "Readings are recorded in litres per second and compared with the nameplate rating.",
        "Item    Value    Unit",
        f"Flow    {120 + p % 60}    L/s",
        f"Head    {30 + p % 25}    m",
    ]


def rss_mb() -> float:
    return round(PROC.memory_info().rss / 2**20, 1)


def build(folder: Path) -> IngestionService:
    s = get_settings()
    return IngestionService(
        repos=Repos(Database(f"sqlite:///{(folder / 'perf.sqlite3').as_posix()}")),
        vectors=KBVectorStore(str(folder / "kb_chroma")),
        embedder=HuggingFaceEmbedder(s.embedding_model, s.embedding_dim),
        extractor_factory=extraction.RuleExtractor,
        upload_dir=str(folder / "uploads"),
        max_upload_bytes=100 * 2**20,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
    )


def ingest(svc: IngestionService, name: str, data: bytes, pages: int):
    kb = svc.create_kb(f"perf-{name}", "")["id"]
    doc = svc.upload(name, data, kb)[0]
    t = time.perf_counter()
    svc.run_pending()
    wall = time.perf_counter() - t
    done = svc.repos.documents.get(doc["id"])
    assert done["status"] == "completed", done.get("error")
    m = svc.repos.jobs.for_document(doc["id"])[-1]["metrics"]
    row = {
        "file": name,
        "pages": pages,
        "bytes": len(data),
        "chunks": m["chunks"],
        "entities": m["entities"],
        "relations": m["relations"].get("stored", m["relations"]) if isinstance(m["relations"], dict) else None,
        "seconds": round(wall, 2),
        "pages_per_second": round(pages / wall, 1),
        "chunks_per_second": round(m["chunks"] / wall, 1),
        "steps_ms": m["timings_ms"],
        "rss_mb_after": rss_mb(),
    }
    t = time.perf_counter()
    svc.reingest(doc["id"], force=True)
    svc.run_pending()
    again = svc.repos.jobs.for_document(doc["id"])[-1]["metrics"]
    row["reingest"] = {
        "seconds": round(time.perf_counter() - t, 2),
        "embed_ms": again["timings_ms"]["embed"],
        "reused": again["embedding"]["reused"],
        "embedded": again["embedding"]["embedded"],
    }
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", default="10,50,200")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "perf_ingest.json")
    args = parser.parse_args()
    sizes = [int(x) for x in args.pages.split(",")]
    s = get_settings()
    rows = []
    tmp = tempfile.mkdtemp(prefix="perf-ingest-")  # Chroma keeps files open on Windows; removed at the end
    t = time.perf_counter()
    svc = build(Path(tmp))
    svc.embedder.embed(["warm up"])  # model load is a start-up cost, reported separately
    load_s = round(time.perf_counter() - t, 1)
    base_rss = rss_mb()
    for pages in sizes:
        rows.append(ingest(svc, f"handbook-{pages}.pdf", make_pdf([page_lines(p) for p in range(1, pages + 1)]), pages))
        print(json.dumps({k: rows[-1][k] for k in ("file", "chunks", "seconds", "pages_per_second")}))
    big = max(sizes)
    items = [("h1", "Stations")]
    for p in range(1, big + 1):
        items += [("h2", page_lines(p)[0])] + [("p", line) for line in page_lines(p)[1:5]]
    rows.append(ingest(svc, f"handbook-{big}.docx", make_docx(items), big))
    md = "# Stations\n\n" + "\n\n".join(
        f"## {page_lines(p)[0]}\n\n" + " ".join(page_lines(p)[1:5]) for p in range(1, big + 1)
    )
    rows.append(ingest(svc, f"handbook-{big}.md", md.encode(), big))
    for row in rows[-2:]:
        print(json.dumps({k: row[k] for k in ("file", "chunks", "seconds", "pages_per_second")}))
    peak = rss_mb()
    out = {
        "machine": {
            "cpu": platform.processor(),
            "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "gpu": False,
            "os": platform.platform(),
        },
        "settings": {
            "embedding_model": s.embedding_model,
            "chunk_size": s.chunk_size,
            "chunk_overlap": s.chunk_overlap,
        },
        "model_load_seconds": load_s,
        "rss_mb_after_model_load": base_rss,
        "rss_mb_peak_seen": peak,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"results: {args.out}")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
