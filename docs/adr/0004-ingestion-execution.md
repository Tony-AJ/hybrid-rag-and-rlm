# ADR-0004: Asynchronous ingestion with an in-process job queue

Status: accepted, 2026-12-05

## Context

Today `/pdf/search` uploads, parses, chunks, embeds and searches in one blocking
request. Embedding a large PDF on CPU can exceed the request timeout. The product
needs persistent ingestion with status (Stage 8).

## Options

- **Synchronous.** Simple, but long requests hit `REQUEST_TIMEOUT_S`, a failure
  loses the work, and there is no progress reporting.
- **In-process background worker.** A single worker thread drains a job table in
  the metadata database. The upload returns `202` with a job id, and `GET /jobs/{id}`
  reports status. No new infrastructure.
- **External queue** (Redis with RQ or Celery). Scales across workers, but adds a
  service. It also needs a multi-writer graph store, which ADR-0003 defers.

## Decision

Use an in-process background worker over a persisted job table. There is one
worker, matching the single graph writer. Jobs are idempotent per document
checksum, so a restart re-queues unfinished jobs. Move to an external queue
together with the graph-store revisit.

## Consequences

- Uploads stop blocking. The UI polls job status.
- Throughput is bounded by one worker, which is acceptable for a single instance.
