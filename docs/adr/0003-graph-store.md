# ADR-0003: Keep NetworkX with JSON persistence; revisit at scale limits

Status: accepted, 2026-12-05

## Context

Every Phase 1–3 result uses the in-process NetworkX graph (`graph_db/`), which is
persisted as JSON. The research corpora have about 160 nodes and about 400 edges. The
retrieval formula traverses at most depth 2 from 5 seeds.

## Options

- **NetworkX in process.** Exact parity with the frozen results and no extra service.
  The whole graph lives in memory, it is rewritten as JSON on persist, and there is a
  single writer.
- **A graph database (Neo4j, Memgraph).** Scales, supports concurrent writers and has
  a query language. It is an operational burden, and parity with the frozen formula
  would have to be re-validated.
- **Edges in the metadata database** (an adjacency table in SQLite or Postgres). One
  store fewer, and depth-2 traversal is two indexed joins.

## Decision

Keep NetworkX for Stages 8–11 behind a `GraphStore` interface. Edges gain typed
relations with provenance: the source chunk and the extraction method (Stage 8,
from R3/R5). Revisit when any of these is reached:

- more than about 1M edges per knowledge base;
- JSON persist above about 1 s;
- a second writer process.

At that point the first candidate is the adjacency table, because it reuses the
metadata database.

## Consequences

- Single-writer ingestion (see ADR-0004).
- Each knowledge base gets its own graph file, which keeps memory bounded per
  tenant.
