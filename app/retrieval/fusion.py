"""Candidate collection and the frozen Phase 1 fusion (`no_hop0_graph`), for production.

This is a re-implementation, not an import: the product image carries no research
code (ADR-0001). The research reference is
`experiments.fusion_ablation.collect_candidates` + `VARIANTS['no_hop0_graph']`,
frozen in `experiment_frozen_retrieval_config.json`. A regression test runs both
on the 60 Meridian queries and requires the same ranked evidence.

Semantics kept exactly:
- vector seeds keep their vector rank; a multi-source BFS over outgoing edges
  visits each node once; every popped node takes graph_score = 1/(1+hop);
- candidate order is seeds in rank order, then graph-only nodes in BFS pop order,
  which is the tie-break;
- min-max normalisation of the seeds' similarity (all 1.0 when fewer than two
  seeds or a range below 1e-6);
- final = alpha*norm (seeds, no graph credit at hop 0) or beta*graph_score
  (graph-only), minus gamma*hop/max_depth, floored at 0, rounded to 4 places,
  stable sort descending.

Added for production, inactive at the frozen settings on the research corpora:
a node budget and a per-node edge budget, so traversal is always bounded. When a
budget stops the walk the result says so (`truncated`).
"""

from __future__ import annotations

import collections
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

FUSION_VERSION = "no_hop0_graph-1.0"
NORM_EPSILON = 1e-6


@dataclass(frozen=True)
class FusionConfig:
    seed_k: int = 5
    top_k: int = 5
    max_depth: int = 2
    alpha: float = 0.6
    beta: float = 0.4
    gamma: float = 0.1
    max_nodes: int = 500
    max_edges_per_node: int = 100

    def as_dict(self) -> Dict[str, Any]:
        return {"fusion": FUSION_VERSION, **asdict(self)}


FROZEN = FusionConfig()


@dataclass
class Edge:
    source: str
    target: str
    type: str
    detail: Dict[str, Any]


@dataclass
class Candidate:
    node_id: str
    text: str
    retrieved_by_vector: bool
    vector_rank: Optional[int] = None
    similarity: Optional[float] = None
    graph_score: float = 0.0
    graph_rank: Optional[int] = None
    hop: int = 0
    reached_from: Optional[str] = None
    via: Optional[Edge] = None
    metadata: Optional[Dict[str, Any]] = None
    norm: Optional[float] = None
    vector_part: float = 0.0
    graph_part: float = 0.0
    penalty: float = 0.0
    score: float = 0.0

    @property
    def origin(self) -> str:
        return "vector" if self.retrieved_by_vector else "graph"


@dataclass
class Collection:
    candidates: Dict[str, Candidate]
    seeds: List[str]
    edges: List[Edge]
    truncated: List[str]


Successors = Callable[[str, int], List[Edge]]
NodeText = Callable[[str], Tuple[Optional[str], Optional[Dict[str, Any]]]]
SuccessorsMany = Callable[[List[str], int], Dict[str, List[Edge]]]
NodesMany = Callable[[List[str]], Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]]


def collect(
    seeds: Iterable[Tuple[str, str, Optional[float], Dict[str, Any]]],
    successors: Successors,
    node: NodeText,
    config: FusionConfig,
    successors_many: Optional[SuccessorsMany] = None,
    nodes_many: Optional[NodesMany] = None,
) -> Collection:
    """Seeds (id, text, similarity or None, metadata) in rank order, then the bounded BFS.

    `successors(node_id, limit)` returns at most `limit` outgoing edges in a stable order.
    `node(node_id)` returns (text, metadata) for a node reached only through the graph.
    The optional `*_many` forms answer for a whole BFS level at once (one query per
    level instead of one per node); results are identical.
    """
    edge_cache: Dict[str, List[Edge]] = {}
    node_cache: Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]] = {}
    candidates: Dict[str, Candidate] = {}
    start: List[str] = []
    for rank, (node_id, text, similarity, metadata) in enumerate(seeds, 1):
        if not node_id or node_id in candidates:
            continue
        candidates[node_id] = Candidate(
            node_id,
            text,
            similarity is not None,
            rank if similarity is not None else None,
            similarity,
            metadata=metadata,
        )
        start.append(node_id)

    queue = collections.deque((node_id, 0, None, None) for node_id in start)
    visited = {node_id: 0 for node_id in start}
    edges: List[Edge] = []
    truncated: List[str] = []
    pops = 0
    while queue:
        current, hops, parent, via = queue.popleft()
        pops += 1
        g_score = 1.0 / (1.0 + hops)
        row = candidates.get(current)
        if row is None:
            if current not in node_cache:
                if nodes_many is not None:
                    batch = [current] + [q[0] for q in queue if q[0] not in candidates and q[0] not in node_cache]
                    node_cache.update(nodes_many(batch))
                else:
                    node_cache[current] = node(current)
            text, metadata = node_cache.get(current, (None, None))
            candidates[current] = Candidate(
                current,
                text or "",
                False,
                graph_score=g_score,
                graph_rank=pops,
                hop=hops,
                reached_from=parent,
                via=via,
                metadata=metadata,
            )
        elif g_score > row.graph_score:
            row.graph_score, row.hop = g_score, hops
            if row.graph_rank is None:
                row.graph_rank = pops
        if hops >= config.max_depth:
            continue
        if current not in edge_cache:
            if successors_many is not None:
                batch = [current] + [q[0] for q in queue if q[1] == hops and q[0] not in edge_cache]
                edge_cache.update(successors_many(batch, config.max_edges_per_node + 1))
            else:
                edge_cache[current] = successors(current, config.max_edges_per_node + 1)
        out = edge_cache.get(current, [])
        if len(out) > config.max_edges_per_node:
            out = out[: config.max_edges_per_node]
            truncated.append(f"edge budget reached at {current}")
        for edge in out:
            if edge.target in visited:
                continue
            if len(visited) >= config.max_nodes:
                if "node budget reached" not in truncated:
                    truncated.append("node budget reached")
                break
            visited[edge.target] = hops + 1
            edges.append(edge)
            queue.append((edge.target, hops + 1, current, edge))
    return Collection(candidates, start, edges, truncated)


def score(collection: Collection, config: FusionConfig) -> List[Candidate]:
    """Score every candidate with `no_hop0_graph` and return them all, best first."""
    cands = collection.candidates
    raw = [c.similarity for c in cands.values() if c.retrieved_by_vector]
    v_min = min(raw) if raw else 0.0
    v_max = max(raw) if raw else 0.0
    v_range = v_max - v_min
    degenerate = len(raw) < 2 or v_range < NORM_EPSILON
    for c in cands.values():
        penalty = (c.hop / config.max_depth) if config.max_depth > 0 else 0.0
        c.penalty = config.gamma * penalty
        if c.retrieved_by_vector:
            c.norm = 1.0 if degenerate else (c.similarity - v_min) / (v_range + NORM_EPSILON)
            graph_credit = 0.0 if c.hop == 0 else config.beta * c.graph_score
            c.vector_part, c.graph_part = config.alpha * (c.norm or 0.0), graph_credit
            final = config.alpha * (c.norm or 0.0) + graph_credit - config.gamma * penalty
        else:
            c.vector_part, c.graph_part = 0.0, config.beta * c.graph_score
            final = config.beta * c.graph_score - config.gamma * penalty
        c.score = round(max(0.0, final), 4)
    return sorted(cands.values(), key=lambda c: -c.score)


def path(collection: Collection, node_id: str) -> List[Edge]:
    """The edges from the seed the BFS started at to this node, in walk order."""
    out: List[Edge] = []
    current = collection.candidates.get(node_id)
    guard = 0
    while current is not None and current.via is not None and guard < 64:
        out.append(current.via)
        current = collection.candidates.get(current.reached_from or "")
        guard += 1
    return list(reversed(out))
