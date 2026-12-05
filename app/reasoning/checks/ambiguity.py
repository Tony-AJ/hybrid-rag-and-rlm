"""Ambiguity and enumeration check amb-1.0 (port of `rlm/ambiguity.py`, PREREGISTRATION_R7.md R7c).

R6 Part B: asked "which component failed when trains were held on the Azure Line",
D retrieved one incident and named its component with confidence, although the
line had six incidents. Every claim was supported, so neither the evidence gate
nor relver fired (R6 H5 not met). R5 found the same shape for lists: a draft that
names one of two procedures, with nothing telling the model a second exists.

amb-1.0 runs after the answer, with no model call:

1. Anchors are the schema entities the question names; answer entities are those
   the answer names besides them (relver-1.1 registry: codes, names, titles).
2. For each answer entity, the shortest typed-relation path (edges in either
   direction, at most 3 hops) from the nearest anchors is found.
3. Candidates are every entity of the same type reached from each of those anchors
   along the same relation sequence, keeping only paths whose every hop relver
   finds **supported by text** (a wrong graph edge cannot add a candidate). With
   several nearest anchors, candidates must be reached from all of them.
4. If the candidates include entities the answer does not name, the answer is
   replaced by an enumeration that says so: "More than one <type> matches: ...".
   Otherwise the answer is kept.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from app.reasoning.checks import relver as v10

AMB_VERSION = "amb-1.0"
MAX_HOPS = 3
ABSTAIN = "INSUFFICIENT EVIDENCE"

Step = Tuple[str, bool]  # (relation, forward?)


class Graph:
    """Typed adjacency in both directions, read through a retriever's relations()."""

    def __init__(self, retriever: Any, nodes: Iterable[str]):
        self.out: Dict[str, List[Tuple[str, str]]] = {}
        self.inc: Dict[str, List[Tuple[str, str]]] = {}
        for node in nodes:
            for relation, targets in (retriever.relations(node) or {}).items():
                for target in targets:
                    self.out.setdefault(node, []).append((relation, target))
                    self.inc.setdefault(target, []).append((relation, node))

    def steps(self, node: str) -> List[Tuple[Step, str]]:
        forward = [((rel, True), target) for rel, target in self.out.get(node, [])]
        backward = [((rel, False), source) for rel, source in self.inc.get(node, [])]
        return forward + backward


def shortest_sequences(graph: Graph, start: str, goal: str) -> List[Tuple[Step, ...]]:
    """All relation sequences of minimal length from start to goal (<= MAX_HOPS)."""
    found: List[Tuple[Step, ...]] = []
    frontier = deque([(start, ())])
    depth_seen: Dict[str, int] = {start: 0}
    best: Optional[int] = None
    while frontier:
        node, seq = frontier.popleft()
        if best is not None and len(seq) >= best:
            continue
        if len(seq) >= MAX_HOPS:
            continue
        for step, nxt in graph.steps(node):
            new = seq + (step,)
            if nxt == goal:
                if best is None or len(new) < best:
                    best, found = len(new), [new]
                elif len(new) == best and new not in found:
                    found.append(new)
                continue
            if depth_seen.get(nxt, MAX_HOPS + 1) >= len(new):
                depth_seen[nxt] = len(new)
                frontier.append((nxt, new))
    return found


def hop_supported(verifier: v10.Verifier, node: str, step: Step, nxt: str) -> bool:
    relation, forward = step
    subject, obj = (node, nxt) if forward else (nxt, node)
    return verifier.verify(subject, relation, obj)["status"] == "supported"


def follow(graph: Graph, verifier: v10.Verifier, start: str, seq: Tuple[Step, ...]) -> Set[str]:
    """Entities reached from start along seq with every hop supported by text."""
    current = {start}
    for step in seq:
        nxt_set = set()
        for node in current:
            for candidate_step, nxt in graph.steps(node):
                if candidate_step == step and hop_supported(verifier, node, step, nxt):
                    nxt_set.add(nxt)
        current = nxt_set
        if not current:
            break
    return current


def check(
    answer: str, question: str, verifier: v10.Verifier, retriever: Any, graph: Optional[Graph] = None
) -> Dict[str, Any]:
    registry = verifier.registry
    base = {"amb_version": AMB_VERSION, "final_answer": answer}
    if ABSTAIN in v10.normalise(answer).upper():
        return {**base, "decision": "keep", "reason": "answer_abstains"}
    anchors = registry.mentions(question)
    named = registry.mentions(answer) - anchors
    if not anchors or not named:
        return {**base, "decision": "keep", "reason": "no_anchor_or_answer_entity"}
    graph = graph or Graph(retriever, registry.types)

    missing: Dict[str, Set[str]] = {}
    traces: Dict[str, Any] = {}
    for entity in sorted(named):
        etype = registry.type_of(entity)
        per_anchor = {a: shortest_sequences(graph, a, entity) for a in sorted(anchors)}
        per_anchor = {a: seqs for a, seqs in per_anchor.items() if seqs}
        if not per_anchor:
            continue
        nearest = min(len(seqs[0]) for seqs in per_anchor.values())
        candidates: Optional[Set[str]] = None
        for anchor, seqs in per_anchor.items():
            if len(seqs[0]) != nearest:
                continue
            reached: Set[str] = set()
            for seq in seqs:
                reached |= {n for n in follow(graph, verifier, anchor, seq) if registry.type_of(n) == etype}
            candidates = reached if candidates is None else candidates & reached
        candidates = candidates or set()
        if entity not in candidates:
            continue  # the answer's own path is not text-supported: relver's job, not ours
        named_same_type = {n for n in named if registry.type_of(n) == etype}
        extra = candidates - named_same_type
        traces[entity] = {"type": etype, "candidates": sorted(candidates), "hops": nearest}
        if extra:
            missing.setdefault(etype, set()).update(candidates)

    if not missing:
        return {**base, "decision": "keep", "reason": "no_unnamed_candidates", "traces": traces}
    parts = []
    for etype, candidates in sorted(missing.items()):
        labels = sorted(registry.labels.get(n, n.split("_", 1)[-1]) for n in candidates)
        parts.append(f"More than one {etype} matches this question: {', '.join(labels)}.")
    final = " ".join(parts) + " Please specify which one you mean if you need a single answer."
    return {
        **base,
        "decision": "enumerate",
        "reason": "unnamed_supported_candidates",
        "final_answer": final,
        "candidates": {t: sorted(c) for t, c in missing.items()},
        "traces": traces,
    }
