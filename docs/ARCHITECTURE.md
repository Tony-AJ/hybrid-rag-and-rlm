# Architecture

Status: Stage 7 (engineering foundation), 2026-12-05. This document describes how the
repository is split and what each part may depend on. It also says which parts are
reused by the product, which are research only, and which are duplicates. Design
decisions are recorded as ADRs in [docs/adr/](adr/).

## 1. Layers

```
            Frontend (React/Vite, Frontend/)  ──HTTP──▶  API (FastAPI, app/)
                                                          │
          ┌───────────────────────────────────────────────┼─────────────────────────────┐
          │ application services (app/service.py today; split in Stages 8–10)            │
          │  ingestion ─▶ parser ─▶ chunking ─▶ embedding ─▶ vector store (Chroma)        │
          │                                   └──────────▶ graph store (NetworkX JSON)    │
          │  retrieval (frozen hybrid) ─▶ RLM loop (rlm/loop.py) ─▶ verification ─▶ answer │
          └───────────────────────────────────────────────┬─────────────────────────────┘
                                                          │ read-only import
                                   research (frozen): rlm/, experiments/, benchmark.py
```

**Dependency rule.** `app/` may import the research code read-only: the RLM loop, the
providers, the evidence gate and relver. Research code must never import `app/`
internals other than the service it benchmarks, `app.service.HybridRetrievalService`.
Research code is never edited for product needs. A product change to a research
component is a new module, which is re-validated against the frozen results. See
[ADR-0001](adr/0001-research-code-boundary.md).

## 2. Module inventory and classification

**reusable** means product code keeps it. **research-only** means it is frozen, read by
the product at most. **duplicate** means it is superseded and is not to be used for new
work. **legacy** means it is kept for reference only.

| Module | Role | Class | Notes |
|---|---|---|---|
| `app/main.py` | FastAPI app, middleware, router mounting | reusable | research routes mounted only with `ENABLE_RESEARCH_ROUTES` |
| `app/config.py` | settings from the environment, with dev / test / prod profiles | reusable | the only place that reads configuration |
| `app/observability.py` | logging, request ids, error schema, request timeout | reusable | |
| `app/dependencies.py` | service singleton | reusable | |
| `app/service.py` | node and edge CRUD, vector / graph / hybrid search, PDF upload-and-search | reusable, to be split | `hybrid_search` is the frozen retrieval formula (pipeline 2.0). Do not change its scoring. Upload, parsing and chunking move to an ingestion service in Stage 8 |
| `app/vector_db.py` | Chroma wrapper and embedding | reusable | the embedding model is injectable; the default is the research model |
| `app/models.py` | API schemas | reusable | |
| `app/routers/{nodes,edges,search,graph,stats,pdf,health}.py` | HTTP endpoints | reusable | |
| `app/routers/rlm.py` | RLM over the benchmark corpora, experiment viewer | research-only (dev) | imports `benchmark.py`. The product answer endpoint is `POST /answers` (Stage 10) |
| `graph_db/` | NetworkX graph with JSON persistence | reusable | see [ADR-0003](adr/0003-graph-store.md) |
| `rlm/loop.py`, `rlm/providers.py` | RLM loop 1.7 and LLM providers | research-only, imported | frozen. The product wraps them and does not edit them |
| `rlm/loop_evidence.py` (gate-1.0), `rlm/relation_verifier.py` (relver-1.0) | evidence gate, relation verifier | research-only, imported by the research route | ported to `app/reasoning/checks/` (Stage 10); equivalence tested on the recorded rows |
| `rlm/completeness.py`, 1.8-ea `ABSTAIN` | completeness check, loop variant | research-only, disabled | not adopted (R5, R1′) |
| `rlm/evaluate.py`, `rlm/robustness_scoring*.py` | scorers | research-only | |
| `experiments/`, `benchmark.py`, `benchmark_corpora/` | runners, benchmark harness, corpora | research-only | hashed by the freeze records |
| `hybrid_retrieval.py`, `main.py` (root) | standalone hybrid retrieval demo | duplicate | superseded by `app/service.py`. Kept because the research manifest and the image include it |
| `ingest_data.py`, `setup_graph.py` | sample-data population scripts | legacy | replaced by the ingestion pipeline in Stage 8 |
| `vector_db/vector.py`, `vector_db/vector1.py` | early Chroma experiments (`vector1.py` uses OpenAI embeddings) | duplicate | superseded by `app/vector_db.py` |
| `vector_db/utils/embedding_cost_calculator.py` | token cost script for a file that is not in the repo | legacy | |
| `scripts/legacy/` | old smoke tests and debug scripts | legacy | |
| `scripts/make_manifest.py`, `scripts/replay_all.py` | research reproduction | research tooling | |
| `Frontend/` | Gloss web app on the `/v1` API (Stage 12); research pages under `/lab` | reusable | see [Frontend/README.md](../Frontend/README.md); the old in-browser TestRunner was removed (the script remains in `scripts/legacy/`) |
| `Dockerfile.*`, `docker-compose.yml`, `nginx.conf` | containers | reusable | the backend image carries no research code and no `.env` |

## 3. Target service boundaries and interfaces

These are the boundaries the product grows into. Each is a Python protocol; the first
implementation is in-process. Stage numbers refer to [ROADMAP_REMAINING.md](../ROADMAP_REMAINING.md).

| Boundary | Interface (sketch) | Today | Stage |
|---|---|---|---|
| API | FastAPI routers under `/v1` with typed response schemas (`app/schemas.py`); error schema `{"error": {code, message, request_id, details}}`; unversioned aliases deprecated | `app/routers/`, [API.md](API.md) | 7 ✅, 11 ✅ |
| Access | `authenticate` → `Principal(id, role, kind, user_id, workspaces)` from a session or key; `require_admin`, `require_user`; `RateLimiter` (requests, model calls, sign-in); workspace gate `app/access.py` (404 outside, 403 for too low a role) | `app/auth.py`, `app/accounts.py`, `app/access.py`; `/v1/auth/*`, `/v1/workspaces`, `/v1/admin/users`, `/v1/admin/audit`; [SECURITY.md](SECURITY.md) | 11 ✅, 13 ✅ |
| Conversations and feedback | `ConversationRepo` (conversations, messages, history), `FeedbackRepo` (ratings, reports, review); follow-up context from earlier questions only (`app/reasoning/conversation.py`) | `/v1/kb/{id}/ask` (JSON or SSE), `/v1/conversations`, `/v1/history`, `/v1/messages`, `/v1/admin/feedback` | 11 ✅ |
| Storage (metadata) | `KnowledgeBaseRepo`, `DocumentRepo`, `JobRepo`, `ChunkRepo`, `GraphRepo`, `TraceRepo`, `ConversationRepo`, `FeedbackRepo`, `ApiKeyRepo` | `app/storage/` (SQLite, 8 migrations; users, workspaces, members, sessions, audit events in migration 8) | 8 ✅, 10 ✅, 11 ✅, 13 ✅, [ADR-0002](adr/0002-metadata-store.md), [ADR-0006](adr/0006-users-workspaces-migrations.md) |
| Ingestion | `IngestionService.upload/process/retry/reingest/delete`, `Worker` | `app/ingestion/service.py`, `worker.py`; `/documents`, `/jobs` | 8 ✅, [ADR-0004](adr/0004-ingestion-execution.md) |
| Parser | `parse(bytes, media_type) -> ParsedDocument(blocks: heading/paragraph/table, page, section)` | `app/ingestion/parsers.py` (PDF, DOCX, MD, TXT) | 8 ✅ |
| Chunking | `chunk_document(doc, doc_id, size, overlap) -> list[Chunk(id, text, page, section, offsets)]` | `app/ingestion/chunking.py` | 8 ✅ |
| Embedding | `Embedder.embed(texts)`, `model`, `dim`; per-KB `KBVectorStore` | `app/ingestion/embedding.py` | 8 ✅ |
| Vector store | `upsert(chunks)`, `search(query, k, filter)`, `delete(ids)`, `count()` | `app/vector_db.py` | 7 ✅ (`count`) |
| Graph store | entities, typed relations (chunk provenance, confidence, verification), mentions | `GraphRepo` + `app/ingestion/extraction.py`; chunk-graph traversal in `app/retrieval/backends.py` | 8 ✅, 9 ✅ |
| Retrieval | `RetrievalEngine.run(backend, Request(query, mode, top_k, ...)) -> evidence`, frozen `no_hop0_graph` by default | `app/retrieval/` (`KBBackend`, `ServiceBackend`); `/retrieval/search`, `/retrieval/debug` ([RETRIEVAL.md](RETRIEVAL.md)) | 9 ✅ |
| LLM providers | `generate(prompt) -> Completion`, `health()`, `describe()`; typed failures; `FallbackProvider`; `UsageMeter` | `app/llm/providers.py` (Groq, Ollama, mock); `/llm/health`, `/llm/usage` | 10 ✅ |
| RLM | `run_loop(retriever, provider, question, Limits) -> LoopResult` (loop 1.7 templates, hard limits) | `app/reasoning/loop.py`, `retrievers.py` (`KBRetriever`, `NodeStoreRetriever`); `rlm/loop.py` frozen | 10 ✅ ([REASONING.md](REASONING.md)) |
| Verification | gate → relver-1.1 → amb-1.0 → cf-1.1; flags `VERIFIER_ENABLED`, `RELATION_VERIFY` | product: `app/reasoning/checks/` (KB verdicts from stored relations); research route: `app/answer_checks.py` over `rlm/` | 7 ✅, 10 ✅ |
| Answer | `answer(ingestion, provider, AnswerRequest, Trace) -> {answer, status, facts, uncertain, citations, documents, checks, usage}` | `app/reasoning/answers.py`; `POST /answers` | 10 ✅ |
| Traces | `TraceRepo.save/get/list` (migration 3) | `GET /traces`, `GET /traces/{id}` (developer-only) | 10 ✅ |
| Evaluation | product eval set and scorer | research scorers | 14 |

## 4. Cross-cutting foundation (Stage 7)

- **Configuration.** All settings come from environment variables, validated at startup
  by `app/config.py`. The `.env` file is read for local runs, and the real environment
  wins. Profiles: `dev`; `test` (temporary stores, research routes off); `prod` (JSON
  logs, research routes off, refuses the mock provider and wildcard CORS). Every
  variable is listed in [.env.example](../.env.example); a test enforces this. See
  [ADR-0005](adr/0005-configuration.md).
- **Logging.** One root handler. Text logs in dev, JSON in prod. Every line carries the
  request id, and every request gets an access log line with status and duration.
- **Request ids.** `X-Request-ID` is propagated if it is a safe token, and generated
  otherwise. It is returned on every response and included in every error body.
- **Errors.** One schema for HTTP errors, validation errors (422 with details) and
  unhandled errors. A 500 hides internals and logs the stack trace.
- **Timeouts.** `REQUEST_TIMEOUT_S` gives a 504 to a request still running at the limit.
  The worker thread of a sync endpoint cannot be cancelled, so its result is discarded.
  `LLM_TIMEOUT_S` is reserved for the provider calls, and is wired into the answer
  service in Stage 9.
- **Health.** `/health` is liveness and touches no dependency. `/ready` is readiness:
  the service is built and the store paths are writable; otherwise it returns 503 with
  the failing checks.
- **Uploads.** Client file names are reduced to a bare `.pdf` name, so they cannot
  traverse paths. Size is capped by `MAX_UPLOAD_MB` (413).
- **Quality gates.** `ruff check` and `ruff format --check` run over `app/`, `tests/`,
  `scripts/` and `graph_db/`; frozen research code is excluded. GitHub Actions runs
  lint, `pytest`, the research manifest check, and the frontend lint and build.

## 5. Running from configuration alone

```powershell
copy .env.example .env      # set LLM_PROVIDER / keys as needed
uvicorn app.main:app        # or: docker compose up --build
curl localhost:8000/ready
```

With `ENABLE_RESEARCH_ROUTES=false`, which is the default outside dev and in the image,
the application imports no benchmark code.
