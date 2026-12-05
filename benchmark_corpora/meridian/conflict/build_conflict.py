"""Build `meridian-conflict-v1` (R7d): Meridian plus register entries that contradict it.

Deterministic. For 3 stations (platform count), 3 maintenance procedures (interval
in days) and 2 service incidents (minutes trains were held), one new "register"
document states a different value. It does not say it supersedes anything, and
nothing marks either document as outdated: the two documents genuinely disagree.

It also writes 12 questions: the 8 conflicted facts (gold: both values) and 4
controls of the same kinds whose facts are not contradicted (gold: the one value).

Writes:
  benchmark_corpora/meridian/conflict/conflict_documents.json   (the 8 new documents)
  benchmark_corpora/meridian/conflict/conflict_items.json       (12 questions)
With --ingest, it also builds separate stores, never touching the Meridian ones:
  db/chroma_db_bench_meridian_conflict/, db/graph_data_bench_meridian_conflict.json
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MERIDIAN = HERE.parent
ROOT = MERIDIAN.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORPUS_ID = "meridian-conflict-v1"
DATASET_VERSION = "r7d-1.0"
VECTOR_PATH = ROOT / "db" / "chroma_db_bench_meridian_conflict"
GRAPH_PATH = ROOT / "db" / "graph_data_bench_meridian_conflict.json"
PROTECTED = {ROOT / "db" / "chroma_db_bench_meridian", ROOT / "db" / "graph_data_bench_meridian.json",
             ROOT / "db" / "chroma_db_service", ROOT / "db" / "graph_data_service.json"}

FACTS = {
    # kind: (id prefix, regex over the source text, unit, delta, question template, register template)
    "platforms": ("station_", r"^(?P<name>.+?) is a .*? with (?P<value>\d+) platforms", "platforms", 1,
                  "How many platforms does {name} have?",
                  "Station facilities register, 2026 edition, entry {ref}. {name} has {value} platforms."),
    "interval": ("procedure_", r"^Maintenance procedure (?P<name>MP-\d+):.*?Scheduled every (?P<value>\d+) days", "days", 30,
                 "How often is maintenance procedure {name} scheduled?",
                 "Maintenance planning register, entry {ref}. Procedure {name} is scheduled every {value} days."),
    "held": ("incident_", r"^Service incident (?P<name>\d{4}/\d{2}) on .*? for (?P<value>\d+) minutes", "minutes", 7,
             "For how many minutes were trains held in service incident {name}?",
             "Service performance log, entry {ref}. In service incident {name} trains were held for {value} minutes."),
}
PLAN = {"platforms": (3, 2), "interval": (3, 1), "held": (2, 1)}  # (conflicted, controls) per kind


def matches(documents, kind):
    prefix, pattern, *_ = FACTS[kind]
    found = []
    for doc in sorted(documents, key=lambda d: d["id"]):
        if doc["id"].startswith(prefix):
            m = re.search(pattern, doc["text"], re.DOTALL)
            if m:
                found.append((doc["id"], m.group("name"), int(m.group("value"))))
    return found


def build():
    documents = json.loads((MERIDIAN / "corpus_documents.json").read_text(encoding="utf-8"))
    new_docs, items = [], []
    for kind, (n_conflict, n_control) in PLAN.items():
        _, _, unit, delta, q_tpl, doc_tpl = FACTS[kind]
        pool = matches(documents, kind)
        assert len(pool) >= 2 * (n_conflict + n_control), f"not enough {kind} facts"
        # Every other fact, so conflicted and control facts interleave across the corpus.
        chosen = pool[::2][: n_conflict + n_control]
        for i, (node_id, name, value) in enumerate(chosen):
            conflicted = i < n_conflict
            item = {"id": 7400 + len(items) + 1, "kind": kind, "query": q_tpl.format(name=name),
                    "source_node": node_id, "unit": unit, "conflicted": conflicted}
            if conflicted:
                ref = f"R{len(new_docs) + 1:03d}"
                other = value + delta
                doc_id = f"register_{ref}"
                new_docs.append({"id": doc_id, "text": doc_tpl.format(ref=ref, name=name, value=other),
                                 "metadata": {"type": "register", "corpus": CORPUS_ID}})
                item["gold"] = {"kind": "conflict", "values": sorted([value, other]), "nodes": [node_id, doc_id]}
            else:
                item["gold"] = {"kind": "value", "values": [value], "nodes": [node_id]}
            items.append(item)
    return new_docs, items


def write(path: Path, payload) -> None:
    path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def ingest(new_docs) -> None:
    assert VECTOR_PATH not in PROTECTED and GRAPH_PATH not in PROTECTED
    if VECTOR_PATH.exists():
        shutil.rmtree(VECTOR_PATH)
    graph = json.loads((MERIDIAN / "corpus_graph.json").read_text(encoding="utf-8"))
    for doc in new_docs:
        graph["nodes"].append({"id": doc["id"], "text": doc["text"], "metadata": doc["metadata"]})
    GRAPH_PATH.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    from app.vector_db import VectorDatabase  # sets Chroma telemetry env first
    import chromadb

    client = chromadb.PersistentClient(path=str(VECTOR_PATH))
    client.get_or_create_collection(name="langchain", metadata={
        "hnsw:space": "l2", "hnsw:search_ef": 400, "hnsw:construction_ef": 400, "hnsw:M": 64})
    vector_db = VectorDatabase(persist_directory=str(VECTOR_PATH))
    docs = json.loads((MERIDIAN / "corpus_documents.json").read_text(encoding="utf-8")) + new_docs
    for start in range(0, len(docs), 50):
        batch = docs[start:start + 50]
        metas = [{k: (", ".join(map(str, v)) if isinstance(v, list) else v) for k, v in {**d["metadata"], "id": d["id"]}.items()}
                 for d in batch]
        vector_db.add_documents([d["id"] for d in batch], [d["text"] for d in batch], metas)
    assert vector_db.count() == len(docs), "vector count mismatch"
    print(f"ingested {len(docs)} documents -> {VECTOR_PATH.name}, graph -> {GRAPH_PATH.name}")


def main() -> int:
    new_docs, items = build()
    write(HERE / "conflict_documents.json", {"corpus_id": CORPUS_ID, "base_corpus": "meridian-transit-v1",
                                              "documents": new_docs})
    write(HERE / "conflict_items.json", {"corpus_id": CORPUS_ID, "dataset_version": DATASET_VERSION, "items": items})
    print(f"{len(new_docs)} conflict documents, {len(items)} questions")
    if "--ingest" in sys.argv:
        ingest(new_docs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
