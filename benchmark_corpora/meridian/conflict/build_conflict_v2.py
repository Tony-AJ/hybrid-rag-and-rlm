"""Build `meridian-conflict-v2` (R8, held-out conflict set `r8d-1.0`).

Same construction as `build_conflict.py` (r7d), on the facts r7d did not use: r7d took
every other fact starting with the first (`pool[::2]`); r8d takes every other fact
starting with the second (`pool[1::2]`). So no r8d fact, document or question was seen
while cf-1.1 or idx-1.1 was written. Different register deltas keep the values new.

Writes:
  benchmark_corpora/meridian/conflict/conflict_v2_documents.json
  benchmark_corpora/meridian/conflict/conflict_v2_items.json
With --ingest: db/chroma_db_bench_meridian_conflict_v2/, db/graph_data_bench_meridian_conflict_v2.json
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_conflict as v1  # noqa: E402

CORPUS_ID = "meridian-conflict-v2"
DATASET_VERSION = "r8d-1.0"
VECTOR_PATH = v1.ROOT / "db" / "chroma_db_bench_meridian_conflict_v2"
GRAPH_PATH = v1.ROOT / "db" / "graph_data_bench_meridian_conflict_v2.json"
DELTA = {"platforms": 2, "interval": 45, "held": 9}
FIRST_ID = 8400


def build():
    documents = json.loads((v1.MERIDIAN / "corpus_documents.json").read_text(encoding="utf-8"))
    new_docs, items = [], []
    for kind, (n_conflict, n_control) in v1.PLAN.items():
        _, _, unit, _, q_tpl, doc_tpl = v1.FACTS[kind]
        pool = v1.matches(documents, kind)
        chosen = pool[1::2][: n_conflict + n_control]
        assert len(chosen) == n_conflict + n_control, f"not enough {kind} facts"
        for i, (node_id, name, value) in enumerate(chosen):
            conflicted = i < n_conflict
            item = {"id": FIRST_ID + len(items) + 1, "kind": kind, "query": q_tpl.format(name=name),
                    "source_node": node_id, "unit": unit, "conflicted": conflicted}
            if conflicted:
                ref = f"S{len(new_docs) + 1:03d}"
                other = value + DELTA[kind]
                doc_id = f"register_{ref}"
                new_docs.append({"id": doc_id, "text": doc_tpl.format(ref=ref, name=name, value=other),
                                 "metadata": {"type": "register", "corpus": CORPUS_ID}})
                item["gold"] = {"kind": "conflict", "values": sorted([value, other]), "nodes": [node_id, doc_id]}
            else:
                item["gold"] = {"kind": "value", "values": [value], "nodes": [node_id]}
            items.append(item)
    return new_docs, items


def ingest(new_docs) -> None:
    assert VECTOR_PATH not in v1.PROTECTED and GRAPH_PATH not in v1.PROTECTED
    if VECTOR_PATH.exists():
        shutil.rmtree(VECTOR_PATH)
    graph = json.loads((v1.MERIDIAN / "corpus_graph.json").read_text(encoding="utf-8"))
    for doc in new_docs:
        graph["nodes"].append({"id": doc["id"], "text": doc["text"], "metadata": doc["metadata"]})
    GRAPH_PATH.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    import chromadb

    from app.vector_db import VectorDatabase

    client = chromadb.PersistentClient(path=str(VECTOR_PATH))
    client.get_or_create_collection(name="langchain", metadata={
        "hnsw:space": "l2", "hnsw:search_ef": 400, "hnsw:construction_ef": 400, "hnsw:M": 64})
    vector_db = VectorDatabase(persist_directory=str(VECTOR_PATH))
    docs = json.loads((v1.MERIDIAN / "corpus_documents.json").read_text(encoding="utf-8")) + new_docs
    for start in range(0, len(docs), 50):
        batch = docs[start:start + 50]
        metas = [{k: (", ".join(map(str, v)) if isinstance(v, list) else v) for k, v in {**d["metadata"], "id": d["id"]}.items()}
                 for d in batch]
        vector_db.add_documents([d["id"] for d in batch], [d["text"] for d in batch], metas)
    assert vector_db.count() == len(docs), "vector count mismatch"
    print(f"ingested {len(docs)} documents -> {VECTOR_PATH.name}, graph -> {GRAPH_PATH.name}")


def main() -> int:
    new_docs, items = build()
    v1.write(HERE / "conflict_v2_documents.json", {"corpus_id": CORPUS_ID, "base_corpus": "meridian-transit-v1",
                                                   "documents": new_docs})
    v1.write(HERE / "conflict_v2_items.json", {"corpus_id": CORPUS_ID, "dataset_version": DATASET_VERSION,
                                               "items": items})
    print(f"{len(new_docs)} conflict documents, {len(items)} questions")
    if "--ingest" in sys.argv:
        ingest(new_docs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
