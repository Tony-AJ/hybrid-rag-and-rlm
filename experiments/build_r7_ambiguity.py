"""Build the R7c held-out ambiguity dataset `r7c-1.0` (PREREGISTRATION_R7.md).

Deterministic rule over the two corpus graphs. None of these questions was seen
while amb-1.0 was designed. The development set was R6 Part B, which used lines.

Ambiguous: the question's entity connects to several answers of the asked type.
  M-eq   Meridian equipment that failed in 2 incidents at 2 stations   (6 of 14, every other)
  N-dev  Northvale devices in events on 2 wards                         (4 of 8, every other)
  N-bld  Northvale buildings whose wards had events with 4 devices      (all 5)
Controls: exactly one answer.
  M-st   Meridian stations with one incident                            (6 of 28, every 4th)
  N-dev1 Northvale devices in one event                                 (all 4)
  N-ward Northvale wards with one event                                 (4 of 20, every 5th)

Writes benchmark_corpora/r7c_ambiguity.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmark_corpora" / "r7c_ambiguity.json"
DATASET_VERSION = "r7c-1.0"


def load(corpus):
    base = ROOT / "benchmark_corpora" / corpus
    docs = {d["id"]: d["text"] for d in json.loads((base / "corpus_documents.json").read_text(encoding="utf-8"))}
    edges = [(e["source"], e["target"], e["type"]) for e in json.loads((base / "corpus_graph.json").read_text(encoding="utf-8"))["edges"]]
    return docs, edges


def name_of(text, pattern):
    return re.match(pattern, text).group(1)


def main() -> int:
    items = []

    def add(corpus, family, ambiguous, query, gold_type, gold, anchor):
        items.append({"id": 7100 + len(items) + 1, "corpus": corpus, "family": family, "ambiguous": ambiguous,
                      "query": query, "anchor": anchor,
                      "gold_answer": {"kind": "entity_set", "entity_type": gold_type, "entities": sorted(gold)}})

    # ---------------- Meridian
    docs, edges = load("meridian")
    at = {s: t for s, t, ty in edges if ty == "occurred_at"}
    cause = {s: t for s, t, ty in edges if ty == "caused_by"}
    by_eq = defaultdict(set)
    for inc, eq in cause.items():
        by_eq[eq].add(at[inc])
    station_name = {s: name_of(docs[s], r"^(.+?) is a ") for s in docs if s.startswith("station_")}
    amb_eq = sorted(e for e, st in by_eq.items() if len(st) >= 2)
    for eq in amb_eq[::2][:6]:
        code = eq.split("_", 1)[1]
        name = name_of(docs[eq], r"^The [\w-]+ (.+?) is ")
        add("meridian", "M-eq", True, f"At which station were trains held after a {code} {name} failure?",
            "station_name", [station_name[s] for s in by_eq[eq]], eq)
    by_st = defaultdict(set)
    for inc, st in at.items():
        by_st[st].add(cause[inc])
    single_st = sorted(s for s, eqs in by_st.items() if len(eqs) == 1)
    for st in single_st[::4][:6]:
        add("meridian", "M-st", False, f"Which component failed when trains were held at {station_name[st]}?",
            "equipment_code", [e.split("_", 1)[1] for e in by_st[st]], st)

    # ---------------- Northvale
    docs, edges = load("northvale")
    ward_of = {s: t for s, t, ty in edges if ty == "occurred_in"}
    dev_of = {s: t for s, t, ty in edges if ty == "involved_device"}
    ward_name = {w: name_of(docs[w], r"^(.+? Ward) is a ") for w in docs if w.startswith("ward_")}
    by_dev = defaultdict(set)
    for ev, dev in dev_of.items():
        by_dev[dev].add(ward_of[ev])

    def dev_label(dev):
        return dev.split("_", 1)[1], name_of(docs[dev], r"^The [\w-]+ (.+?) is ")

    amb_dev = sorted(d for d, ws in by_dev.items() if len(ws) >= 2)
    for dev in amb_dev[::2][:6]:
        code, name = dev_label(dev)
        add("northvale", "N-dev", True, f"On which ward did an adverse event involving a {code} {name} occur?",
            "ward_name", [ward_name[w] for w in by_dev[dev]], dev)
    for dev in sorted(d for d, ws in by_dev.items() if len(ws) == 1):
        code, name = dev_label(dev)
        add("northvale", "N-dev1", False, f"On which ward did an adverse event involving a {code} {name} occur?",
            "ward_name", [ward_name[w] for w in by_dev[dev]], dev)
    houses = defaultdict(set)
    for s, t, ty in edges:
        if ty == "houses":
            houses[s].add(t)
    for bld in sorted(houses):
        devices = {dev_of[ev] for ev, w in ward_of.items() if w in houses[bld]}
        name = name_of(docs[bld], r"^The (.+?) is a clinical building")
        add("northvale", "N-bld", True, f"Which device was involved in an adverse event in the {name}?",
            "device_code", [d.split("_", 1)[1] for d in devices], bld)
    by_ward = defaultdict(set)
    for ev, w in ward_of.items():
        by_ward[w].add(dev_of[ev])
    for ward in sorted(w for w, ds in by_ward.items() if len(ds) == 1)[::5][:4]:
        add("northvale", "N-ward", False, f"Which device was involved in the adverse event on {ward_name[ward]}?",
            "device_code", [d.split("_", 1)[1] for d in by_ward[ward]], ward)

    payload = {"dataset_version": DATASET_VERSION, "rule": __doc__.strip().splitlines()[0],
               "counts": {f: sum(i["family"] == f for i in items) for f in sorted({i["family"] for i in items})},
               "items": items}
    OUT.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"{len(items)} items -> {OUT.relative_to(ROOT)} {payload['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
