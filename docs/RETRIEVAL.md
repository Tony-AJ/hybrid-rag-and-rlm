# Retrieval engine (Stage 9)

Retrieval over a knowledge base (KB) built by ingestion ([INGESTION.md](INGESTION.md)). It returns
ranked evidence, and each item says why it was returned: its origin, its scores, the graph
path that reached it and its source. Code: `app/retrieval/` (no research imports, ADR-0001).

```
query ─► embed ─► Chroma kb_<id> top seed_k (completed documents, optional document filter)
                         │
                         ▼
          bounded BFS over the chunk graph (relation direction, depth, node and edge budgets)
                         │
                         ▼
          frozen fusion no_hop0_graph ─► top_k ─► + exact-ID chunks ─► evidence (+ debug)
```

## Modes

| Mode | Seeds | Ranking |
|---|---|---|
| `hybrid` (default) | top `seed_k` chunks by vector similarity | frozen Phase 1 fusion `no_hop0_graph` over seeds and graph neighbours |
| `vector` | top `top_k` chunks by vector similarity | similarity |
| `graph` | chunks that mention an entity named in the query (identifiers exactly; names as whole words), most matched entities first | `beta / (1 + hop) - gamma * hop / max_depth`. The seed's `origin` is `entity` |

**Chunk graph.** Chunk A has an edge to chunk B when A states a relation `subject -[type]-> object`
and B mentions the object. The edge keeps the relation type, subject, object, the evidence
sentence, the confidence and the verification status. Edges whose confidence is below
`min_confidence` are skipped. The default 0.5 skips `co_mentioned` links, which have
confidence 0.3. With `verified_only`, only `supported` relations are followed. For each chunk,
edges are ordered by relation, object, document and chunk position, so traversal is
deterministic.

**Frozen fusion** (from `experiment_frozen_retrieval_config.json`): seed_k 5, top_k 5, max_depth 2,
alpha 0.6, beta 0.4, gamma 0.1. The score is computed as follows:

- **Seed** (a chunk found by the vector search): `alpha * norm(similarity) - gamma * hop / max_depth`. Seeds get no graph credit.
- **Graph-only node** (reached only through the graph): `beta / (1 + hop) - gamma * hop / max_depth`.
- **Both:** the result is floored at 0, rounded to 4 places, and sorted with a stable sort, so ties keep seed order and then BFS order.

`norm` is the min-max of the seed similarities. It is 1.0 for every seed when there are fewer
than two seeds or when the range of similarities is below 1e-6. Similarity is `1 - L2² / 2`,
which is the cosine for unit vectors, the same as the research store. The research reference is
`experiments.fusion_ablation`. Production re-implements it and does not import it.

**Exact identifiers.** With `exact_ids` (the default), the engine looks for identifiers written in
the query, such as `TX-440` or `2026/01`. A chunk that states one of them is added after the
ranked list with `origin: exact_id`, `rank: null` and the matched `identifier`, unless the ranked
list already contains it. Ranked results are never reordered, so the frozen fusion is unchanged.
R7 and R8 showed that dense retrieval misses exact identifiers.

**Bounds.** The following limits apply:

| Limit | Value |
|---|---|
| `max_depth` | ≤ 3 |
| `top_k`, `seed_k` | ≤ 50 |
| `max_nodes` (candidate budget) | default 500 |
| `max_edges_per_node` | default 100 |

When a budget stops the walk, `truncated` is set and a warning names the budget. At the frozen
settings the budgets never apply to the research corpora; the regression test asserts this.

Only `completed` documents are searched, so a document that is being re-processed is never
half visible.

## API

| Method and path | Purpose |
|---|---|
| `POST /retrieval/search` | evidence for a query |
| `POST /retrieval/debug` | the same, plus `debug`: seeds, every traversed edge, every scored candidate, the final ranking |
| `GET /retrieval/config` | the frozen defaults and the limits |

Request body:

| Field | Meaning |
|---|---|
| `query` | the question |
| `kb_id` | the knowledge base; if omitted, the KB named `default` |
| `mode` | `hybrid`, `vector` or `graph` |
| `top_k`, `seed_k`, `max_depth`, `max_nodes`, `max_edges_per_node` | override the defaults |
| `document_ids` | search only these documents |
| `verified_only` | follow only `supported` relations |
| `min_confidence` | skip edges below this confidence |
| `exact_ids` | add chunks that state an identifier written in the query |

Each evidence item has these fields:

| Field | Content |
|---|---|
| `rank` | position in the ranked list (`null` for exact-ID additions) |
| `node_id` | the chunk id |
| `origin` | `vector`, `graph`, `entity` or `exact_id` |
| `vector_rank`, `similarity` | the vector search position and similarity |
| `hop`, `reached_from` | the graph distance and the chunk it was reached from |
| `path` | the edges from the seed, each with type, subject, object, evidence, confidence and verification |
| `scores` | `vector_norm`, `vector_part`, `graph_score`, `graph_part`, `penalty`, `final` |
| `score` | the final score |
| `text` | the chunk text |
| `source` | `document_id`, `filename`, `title`, `page`, `section`, `ordinal`, `char_start`, `char_end` |
| `relations` | the chunk's typed relations |

The response also has `counts`, `warnings` (an empty KB, no entity found, a budget reached,
filtered documents not searched), `truncated`, `config`, `filters` and `timings_ms` (per step and
total).

Errors:

| Status | When |
|---|---|
| 404 | unknown KB, or no `default` KB yet |
| 422 | invalid parameters |
| 409 | the query model differs from the KB's embedding model |

## Regression with the frozen research retrieval

`tests/test_retrieval_regression.py` runs every query of Meridian (60) and Northvale (44)
through the engine at its defaults. It runs them on the same stores through
`rlm.loop.FrozenRetriever`, the retriever behind every research result. It requires the same
chunk ids in the same order, with the same hops, origins and texts.

**Result: 60/60 and 44/44 identical.** A property test (300 random graphs and seed sets)
compares the fusion with the research scorer directly.

## Latency

Measured with `python scripts/retrieval_latency.py`, which builds a 40-page synthetic PDF with
the real embedding model on CPU: 120 chunks, 444 entities and 840 relations, 50 queries per mode.

| Mode | p50 | p95 | max |
|---|---|---|---|
| vector | 15 ms | 21 ms | 22 ms |
| graph | 6 ms | 9 ms | 9 ms |
| hybrid | 23 ms | 26 ms | 27 ms |

In hybrid mode, about 7 ms goes to embedding the query, 7 ms to the Chroma search and 7 ms to the
traversal. The research stores give about 12 ms at p50 and 18 ms at p95 (Meridian), and about
10 ms and 14 ms (Northvale).

Two things keep latency predictable:

- **Graph cache.** Each KB's chunk graph is loaded in one query and cached in memory, keyed by
  the KB, the edge filters and the `(id, updated_at)` of its completed documents. A new,
  re-ingested or deleted document therefore changes the key, and a stale graph is never used.
  The first query after a change pays the build, about 100 ms here. KBs with more than 200,000
  relations are not cached and fall back to one query per BFS level.
- **`gc.freeze()` after startup** (`app/main.py`). Without it, a full Python garbage collection
  over the loaded model and stores paused random requests for about 120 ms (p95 hybrid 141 ms).

## Limits

- Entity seeds for `graph` mode come from the names the rule extractor found. A query that names
  nothing in the KB returns no evidence and a warning. `hybrid` does not depend on this.
- There is no keyword (BM25) index. Exact identifiers are covered by the identifier index.
- Answering over this evidence with the RLM loop and the answer checks is Stage 10.
