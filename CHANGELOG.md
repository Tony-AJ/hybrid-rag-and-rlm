# Changelog

## v1.0.0 (2026-12-19)

The first release of the product built on the research results. The research itself closed
earlier with tag `phase3-final` (2026-12-05) and the R7/R8 follow-ups.

**Product**

- `/v1` API: knowledge bases, document upload (PDF, DOCX, Markdown, text) with background
  ingestion and versions, hybrid vector + graph retrieval, answers from a bounded
  retrieve-and-reason loop, conversations with streaming, history, ratings and reports
  ([API.md](docs/API.md)).
- Answer checks on every answer: evidence gate, relation verification, ambiguity enumeration,
  conflict detection. Every sentence is cited or marked unsupported.
- Gloss web app: upload, ask, marked answers with sources, map, passage search, history,
  workspaces, account, and admin pages ([USER_GUIDE.md](docs/USER_GUIDE.md)).
- People, sessions, API keys, workspaces with viewer, editor and owner roles; isolation on
  every route; audit log; retention and erasure ([SECURITY.md](docs/SECURITY.md)).

**Quality, performance and operations**

- 852 tests with a 93% coverage floor, a browser smoke test and a container staging test in
  CI; a product evaluation set separate from the research benchmark ([EVALUATION.md](docs/EVALUATION.md)).
- Vector reuse for unchanged chunks, query caches, per-question token budgets, a cost estimate
  on each answer, and a load test ([PERFORMANCE.md](docs/PERFORMANCE.md)).
- Production containers, HTTPS, metrics and alerting, online and scheduled backups with a
  tested restore, release and rollback procedure ([DEPLOYMENT.md](docs/DEPLOYMENT.md),
  [OPERATIONS.md](docs/OPERATIONS.md)).

**Known limitations**

- Relation verification blocks some correct answers whose facts sit in tables or short
  "X is Y" sentences. Whether to keep it on by default is an open owner decision.
- Multi-step questions on real-style documents often stop one hop short.
- One API process with SQLite. No public deployment yet.
- Personal PDFs committed early in the repository's history are still in the history. Removing
  them needs a history rewrite, which is pending the owner's decision.
