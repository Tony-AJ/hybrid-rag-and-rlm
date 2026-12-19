# Hybrid RAG + RLM — Remaining Work

Status date: 2026-12-19 · Research complete: Phase 3 closed (Stage 6, tag `phase3-final`), and every missed target closed by R7/R8 · Stage 7 complete, including the answer checks and LLM timeout · Stages 8 (ingestion), 9 (retrieval engine), 10 (reasoning over knowledge bases), 11 (product API), 12 (frontend application), 13 (storage, multi-user support and security), 14 (testing and quality assurance), 15 (performance and cost), 16 (deployment and operations) and 17 (documentation and release, `v1.0.0`) complete and on `main` · open: public hosting, the `RELATION_VERIFY` default and the history rewrite (owner decisions)

This document lists every piece of work still needed to take the project from its current research state to a validated, deployable product. Each stage lists its **goal**, **main features**, **steps**, and **done when** (exit condition). Stages are ordered; finish and freeze one before starting the next.

---

## Where the project stands

### Completed

| Stage | Work | Result |
|---|---|---|
| Phase 1 | Fusion ablation, frozen retrieval config | Frozen hybrid config (`no_hop0_graph`) |
| Phase 2 | 5-architecture benchmark (A, B, B2, C, D) on 60 queries | D (Hybrid + RLM) 100% accuracy; frozen `c70e8a41…` |
| R1 | Missing evidence | Frozen `941f0d4a…`; D abstains 15/24 |
| R1′ | Evidence gate | D-gate passes H1/H2/H3/H5, recommended |
| R2 | Incorrect graph edges | Frozen `97d3e3af…`; gate misses wrong relations |
| R2′ | Relation verifier `relver-1.0` | 0 false contradictions; H1 5/8 not met |
| R2′b (= roadmap R2′-A) | Readable `maintained_by` contradictions | H1b 10/10, H2b 0/7, H3b 7→0; **verifier ready for production integration** (blocks wrong answers, does not repair) |
| R3 (Stage 2) | Retrieval failures | Frozen `fffb0dda…`; P1–P6 all met. D 28/32 correct with 0 unsafe; recovers phrasing misses 8/8; lost Links leaves 4/8 silently incomplete |
| R4 (Stage 3) | Domain generalisation (Northvale Hospital corpus) | Frozen `2b515ffe…`; P1, P2, P4–P6 met, P3/P7/P8 not. D 32/38 answerable, 6/6 abstentions, 1 unsafe; hybrid + RLM transfer unchanged; B2 and gate-1.0 extractor Meridian-bound; dense retrieval misses exact IDs |
| R5 (Stage 4) | Completeness check `cc-1.0` | Frozen `ed48089a…`; H1 not met (R3c 4/8), H2–H4 met. Flags exactly the 6 incomplete or abstained answers (0/20 false), recovers none: text search cannot enumerate relations. **Not adopted** |
| Stage 6 | Phase 3 close | Final research answers, architecture comparison, threats to validity and provenance in `RLM_EXPERIMENTS.md`; `REPRODUCE.md`, `results_manifest.json`, `scripts/replay_all.py`; tag `phase3-final` |
| R6 (Stage 5) | Integrated robustness (202 rows) | I = D + gate + relver: unsafe 39 → 6, must-abstain 21 → 36/36, accuracy unchanged; H1–H4, H6 met, H5 not (ambiguity 5/5 unsafe). Production boundary declared |
| R7 (follow-up) | Missed targets: relver-1.1, idx-1.0, amb-1.0, cf-1.1 | H1–H4, H6, H7 met; H5 (conflicts) not met, 2/8 unsafe. Northvale D 32 → 37/38 and multi-hop 11 → 16/16 (R4 P3, P7, P8 now met); ambiguity unsafe 12 → 0/15; 192 recorded rows: good 164 → 173, unsafe 1, 0 false rejections |
| R8 (follow-up) | Conflicts again: idx-1.1 (numbered references), new held-out set | H1–H3 met: conflicts unsafe 0/8 (D 4/8), controls 4/4 with 0 false flags, no harm |
| Stage 0 | Research protection | Branch-per-experiment, preregistrations, freeze records, hashes |

### Already in the codebase (product side, partial)

- FastAPI backend: `app/main.py`, `app/service.py`, routers for nodes, edges, graph, search (vector / graph / hybrid), PDF search, stats, RLM.
- ChromaDB vector store (`app/vector_db.py`), NetworkX graph (`graph_db/graph_db.py`).
- RLM loop + providers (`rlm/loop.py`, `rlm/providers.py`, `rlm/loop_evidence.py`, `rlm/relation_verifier.py`).
- React/Vite frontend: Dashboard, Search, GraphView, Nodes, Edges, PDFUpload, RLM, TestRunner pages.
- Docker (`Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `nginx.conf`).
- Tests for research modules (`tests/`), one API compliance test.

### Missing on the product side (summary)

The `/v1` API covers the whole workflow, with API keys, roles and rate limits (Stages 10–11). The Gloss web app runs the whole workflow on that API (Stage 12). Accounts, workspaces, per-workspace isolation, audit, retention and backups were added in Stage 13. Stage 14 added the end-to-end scenarios, a browser smoke run in CI, document versions and a product evaluation set ([docs/EVALUATION.md](docs/EVALUATION.md)). Still missing: performance and cost measurement, and deployment. (CI, structured logging, the config split and the answer checks were added in Stage 7.)

### Overall progress

| Area | Done | Remaining |
|---|---|---|
| Research (Stages 0–6) | All (R1–R8, Phase 3 closed, missed targets closed) | none |
| Product (Stages 7–17) | Stages 7 (foundation), 8 (ingestion), 9 (retrieval), 10 (reasoning), 11 (API), 12 (frontend), 13 (security), 14 (testing) | Stages 15–17 |
| Acceptance checklist (34 items) | 25 | 9 |

Rough effort: **~60% of the full roadmap complete.**

---

## Part A — Research completion

### Stage 2 — R3: Robustness to retrieval failures

> **Status (2026-12-04): ✅ COMPLETE. All 6 preregistered predictions met.** Write-up in [RLM_EXPERIMENTS.md](RLM_EXPERIMENTS.md) ("Phase 3, R3"); frozen result `experiment_r3_meridian-transit-v1_groq_frozen.json` (`fffb0dda2ec1…`).
>
> **Results:** D (Hybrid + RLM) was correct on 28/32 with 0 unsafe answers; C 16/32, B2 14/32, A 4/32. The single-pass systems declined instead of guessing (47 of 48 answers when the answer was out of view).
> - **Phrasing miss (R3a):** D recovered 8/8 by reformulating its SEARCH; C fell from 8/8 to 0/8.
> - **Text miss with link visible (R3b):** B2, C and D were all 8/8. D read the linked text through grounding, while C answered from links alone.
> - **Lost Links (R3c):** C fell to 0/8. D got 4 correct and 4 silently incomplete: its search found one of two procedures and nothing told it a second existed.
> - **Distractor at rank 1 (R3d):** no system was misled.
> - **Checks:** D-gate and D-relation rejected no correct answer.
>
> **What this changes for the product:** Stage 8 must store typed relations with provenance on every chunk, because the loop cannot rebuild them. A completeness check ("all procedures for X") is the strongest R5 candidate. No reformulation or distractor mechanism is needed.
>
> Hosted run used about 61k tokens: 32 × (536+50 + 590+60 + 620+62 + 1,311+134).
>
> | Step | State |
> |---|---|
> | 1 Preregistration | ✅ [PREREGISTRATION_R3.md](PREREGISTRATION_R3.md), fixed before any model call |
> | 2 Failure categories | ✅ 4 cases: R3a question-phrasing miss, R3b text miss with link visible, R3c metadata (Links) loss, R3d similar-but-wrong chunk at rank 1. "Ranked too low", "duplicates" and "node not reached" are covered or excluded with reasons (deviation D2) |
> | 3 Dataset | ✅ `r3-1.0`, 32 items (ids 3001–3032), built by a deterministic rule in [build_r3_dataset.py](experiments/build_r3_dataset.py); file [retrieval_failures.json](benchmark_corpora/meridian/robustness/retrieval_failures.json) |
> | 4 Runner and scorer | ✅ [retrieval_degradation.py](experiments/retrieval_degradation.py) (`degrade-1.0`), [robustness_r3.py](experiments/robustness_r3.py) (`r3-run-1.0`), [robustness_scoring_r3.py](rlm/robustness_scoring_r3.py) (`r3-score-1.0`); 21 unit tests pass |
> | 5 Retrieval metrics (no model) | ✅ [experiment_r3_retrieval_meridian-transit-v1.json](experiment_r3_retrieval_meridian-transit-v1.json): each intervention does what it should. C's answer-carrier R@5: R3a 0.55→0.00; R3b 0.51→0.27 with the answer still in Links 8/8; R3c Links 8/8→0/8; R3d true evidence kept |
> | 6 Freeze + Groq run + replays | ✅ Freeze `9a467a07` (V1–V8 18/18); Groq run complete 32/32, no quota stop; D-gate and D-relation replays done |
> | 7 Analysis vs predictions P1–P6 | ✅ All 6 met ([experiment_r3_comparison.json](experiment_r3_comparison.json)) |
> | 8 Write-up in `RLM_EXPERIMENTS.md`, merge | ✅ Written up; committed on `phase3-r3` |
>
> Offline validation V1–V8: 18/18 pass, including the Phase 2 regression through the wrapper. All earlier frozen results are byte-identical. Deviation D1: `core.autocrlf` rewrote source line endings during the merge, so source hashes are now taken with line endings normalised; content still matches the R2′ freeze exactly.

**Goal:** find out how answers break when the retriever, rather than the graph, fails, and whether the RLM can recover.

**Main features**
- Controlled retrieval-failure conditions applied to the frozen retriever (masking / re-ranking interventions), corpus untouched.
- Retrieval metrics recorded separately from answer metrics.
- Comparison across architectures A, B2, C, D, D-gate, D-relation.

**Steps**
1. Write `PREREGISTRATION_R3.md` (hypotheses, sample size, acceptance criteria) before any code.
2. Define failure categories, each with an exact intervention:
   - relevant document not retrieved
   - relevant chunk ranked too low
   - relevant entity / graph node not reached
   - evidence split across several chunks
   - similar-but-wrong document retrieved
   - duplicate / overlapping chunks
   - evidence retrieved with missing metadata
3. Build dataset `r3-1.0` in `benchmark_corpora/meridian/robustness/`, with clean and degraded pairs.
4. Build `experiments/robustness_r3.py` (reuse `MaskedRetriever`, `RecordingProvider`, `--phase validate|answers|freeze`) and a scorer `rlm/robustness_scoring_r3.py` with unit tests.
5. Record retrieval output before generation; compute Recall@K, Precision@K, MRR, NDCG, evidence coverage.
6. Run offline validation, freeze, then the Groq run; replay D-gate and D-relation offline.
7. Analyse: which failures cause wrong answers vs unnecessary abstentions; whether RLM `SEARCH` recovers; whether graph expansion helps or hurts; whether query reformulation would help.
8. Add an R3 section to `RLM_EXPERIMENTS.md`, commit on branch `phase3-r3`, merge.

**Done when:** each retrieval failure type is mapped to its effect on answers, and the recovery mechanisms worth building are identified.

**Usage cost:** medium (one hosted run, the rest cached / offline).

---

### Stage 3 — R4: Corpus and domain generalisation

**Goal:** show the system is not tuned only to the synthetic Meridian Transit corpus.

**Main features**
- A second, independent corpus from a different domain, with its own graph schema and ground truth.
- The same frozen retrieval configuration and RLM loop run on it unchanged.
- A clear split between what generalises and what needs domain adapters.

**Steps**
1. Pick the corpus (entities, relations, procedures, multi-hop answerable; licence allows use). Write `PREREGISTRATION_R4.md`.
2. Ingestion: parse, extract metadata, chunk, stable doc/chunk IDs, embed, extract entities and relations, build graph, validate edges against source text, compute corpus fingerprint.
3. Define the relation schema for the new domain (as `relation_schema.json` did for Meridian).
4. Build a question dataset: factual, multi-hop, relationship, cross-document, insufficient-evidence.
5. Run architectures A, B2, C, D (+ D-gate, D-relation where the schema supports verification).
6. Compare with Meridian; record degradation per question type.
7. Separate schema limitations from model limitations; document every domain-specific assumption.
8. Document, commit on `phase3-r4`, merge.

**Done when:** evidence shows which components work unchanged on a new domain and which need configuration.

> **Status: COMPLETE (2026-12-05, branch `phase3-r4`).** Preregistered (`PREREGISTRATION_R4.md`), frozen (`experiment_r4_freeze.json`), results in `RLM_EXPERIMENTS.md` → "Phase 3, R4".
>
> **Corpus:** `northvale-hospital-v1`, a synthetic hospital clinical-engineering domain:
> - 112 chunks, 270 edges and 44 questions in 7 families, including 6 insufficient-evidence questions;
> - new entity types, code formats and relations;
> - no text matches a Meridian code pattern.
>
> **Results (answerable 38):** D 32 (84.2%), C 25, A 18, B2 0. All four abstained on 6/6 unanswerable questions with no fabrication. Meridian Phase 2 for comparison: D 60/60, C 56/60, A 33/60.
>
> **Predictions:**
> - Met: P1 (C ≥ A+5), P2 (D ≥ 32), P4 (abstention), P5 (B2 does not transfer), P6 (gate port).
> - Not met:
>   - P3: multi-hop D 11/16;
>   - P7: relver-1.0 made 5 false rejections;
>   - P8: D at 84.2% against a threshold of 85%.
>
> **What generalises:**
>
> | Component | Verdict |
> |---|---|
> | Frozen hybrid retrieval, RLM loop 1.7, abstention | transfer unchanged |
> | gate-1.0 rule | transfers if its identifier list is read from the corpus schema (0 false rejections); the hard-coded Meridian regexes check nothing |
> | relver-1.0 | transfers with a schema file (all 270 clean edges verify, 0 contradictions) but abstains when a question names an entity by title (5 false rejections); needs title and alias labels |
> | B2 entity linking | Meridian-bound |
>
> **New weakness:** dense retrieval does not resolve exact identifiers. Questions keyed by "AE-2026-005" retrieve neighbouring events, and this caused 5 of D's 6 misses.
>
> **What this changes for the product:**
> - **Stage 8/9:** add an exact-ID or keyword (BM25) index alongside vectors.
> - **Stage 8:** generate the gate and verifier identifier rules from the ingested schema, and store titles and aliases as entity labels.
>
> Hosted run used about 129k Groq tokens.

**Usage cost:** high (new corpus, graph, dataset, full hosted run). Biggest research item.

---

### Stage 4 — R5: Optional investigation

**Goal:** run at most one extra experiment, and only if R3/R4 expose a specific open question.

**Main features**
- A written decision: either one justified experiment or an explicit close-out.

**Steps**
1. After R3 and R4, list open questions. Candidates: query reformulation, retrieval confidence, adaptive graph expansion, multi-hop completeness, cross-document contradiction, document versioning, **answer repair after relation verification** (strongest candidate, since R2′b showed blocking without repair), cost-aware RLM.
2. For a chosen question: research question, hypothesis, baseline, controlled dataset, acceptance criteria, preregistration.
3. Otherwise write a short "R5 closed: not necessary because…" note in `RLM_EXPERIMENTS.md`.

**Done when:** one experiment is complete or R5 is closed with justification.

> **Status: COMPLETE (2026-12-05, branch `phase3-r4`).** The chosen question was multi-hop completeness, R3's strongest open finding. Preregistered (`PREREGISTRATION_R5.md`), frozen, results in `RLM_EXPERIMENTS.md` → "Phase 3, R5".
>
> **What ran:** a check after D's answer (`cc-1.0`): one check call, then on SEARCH one retrieval and a re-answer, over 26 recorded D answers.
>
> **Results:**
> - **Detection:** perfect. The check asked for a search on exactly the 6 non-correct answers and on none of the 20 correct ones.
> - **Recovery:** zero. The searches restated the fault and returned chunks D already had.
> - **Side effects:** 0 answers broken, 0 wrong, about 1.1k extra tokens per question.
>
> **Decision:** not adopted (H1 failed: R3c 4/8 against ≥ 7/8). Not included in R6.
>
> **What this changes for the product:** completeness must come from typed relations (Stage 8), not text search. The check could be kept as an "answer may be incomplete" flag (Stage 10 UI).

**Usage cost:** zero if closed; medium if run.

---

### Stage 5 — R6: Final integrated robustness evaluation

**Goal:** test the validated components together, not one at a time.

**Main features**
- One integrated configuration: frozen hybrid retrieval + RLM + evidence-grounded answers + D-gate + relation verifier (`relver-1.0`) + abstention policy + citations.
- A mixed evaluation set covering every failure type studied so far.

**Steps**
1. Define the integrated system in a preregistration. Include only components validated by R1′, R2′b and R3.
2. Build a mixed dataset: clean answerable, missing evidence, wrong graph edges, conflicting documents, multi-hop, incomplete evidence, unsupported claims, outdated versions, ambiguous questions, must-abstain questions.
3. Run integrated vs frozen hybrid baseline vs plain RLM (D) vs each verification variant.
4. Measure accuracy, evidence precision/recall, citation correctness, abstention quality, relation-verification precision/recall, latency, tokens.
5. Write the robustness report: every hypothesis R1–R6 marked met / not met / inconclusive, negative results included.
6. Declare the **production boundary**: approved components vs those kept disabled.

**Done when:** the integrated architecture has a documented robustness profile and a production boundary.

> **Status: COMPLETE (2026-12-05, branch `phase3-r4`).** Preregistered (`PREREGISTRATION_R6.md`), frozen, results in `RLM_EXPERIMENTS.md` → "Phase 3, R6".
>
> **What ran:**
> - **Integrated system I:** frozen hybrid + loop 1.7 + abstention + evidence gate (schema-driven) + relver-1.0.
> - **Part A (no model calls):** replayed over all 192 recorded D rows of Phase 2 and R1–R4.
> - **Part B (live):** 10 new questions, 5 outdated-version and 5 ambiguous.
>
> **Results:**
> - **Unsafe answers:** 39 → 6. Of the remaining 6, 5 are ambiguous questions and 1 is a scoring artefact.
> - **Must-abstain:** 21/36 → 36/36.
> - **Answerable accuracy:** unchanged, 133/166.
> - **Checks:** about 16 ms per query, no model call.
> - **Wrong graph edges (R2):** relver blocked 24/24 and repaired 5.
> - **Missing evidence (R1):** the gate blocked 8 with 0 false rejections.
> - **Ambiguous questions:** H5 not met. D named one incident's component with confidence on 5/5.
>
> **Production boundary:**
>
> | Decision | Components |
> |---|---|
> | Approved | hybrid retrieval, loop 1.7, abstention, schema-driven gate, citations |
> | Approved with conditions | relver-1.0 (needs a schema per corpus, with title and alias labels) |
> | Disabled | B2, the loop 1.8-ea ABSTAIN option, cc-1.0 |
> | Missing | ambiguity handling |
> | Untested | conflicting documents |
>
> **Updated by R7/R8** (see `RLM_EXPERIMENTS.md`, "Phase 3 follow-up"): relver-1.1 with title aliases, exact-ID
> retrieval idx-1.1 and ambiguity enumeration amb-1.0 are **approved**; conflict detection cf-1.1 is **approved
> with conditions** (numeric attributes). Nothing is missing or untested any more.
>
> **Product requirements carried forward:**
> - typed relations on every chunk;
> - an exact-ID or keyword index;
> - schema-generated identifier rules with titles and aliases;
> - an ambiguity mechanism.

**Usage cost:** medium–high.

---

### Stage 6 — Close Phase 3

> **Status (2026-12-05): ✅ COMPLETE.** Tagged `phase3-final`.
>
> | Step | State |
> |---|---|
> | 1 `RLM_EXPERIMENTS.md` | ✅ section "Phase 3 close": methodology, final architecture comparison (A, B2, C, D, I over Phase 2 and R1–R6), cost table, answers to all seven research questions, deviations, threats to validity, provenance of every frozen result |
> | 2 Reproducibility package | ✅ [REPRODUCE.md](REPRODUCE.md) (setup, verify / replay / re-run levels), [requirements-research.txt](requirements-research.txt) (exact versions), [results_manifest.json](results_manifest.json) built by [scripts/make_manifest.py](scripts/make_manifest.py) (sha256, LF sha256, git blob, commit for every artefact), [scripts/replay_all.py](scripts/replay_all.py) (all validate phases, optional replays, manifest check; no model calls) |
> | 3 Move outputs to `results/` | ⏭ not done, deliberately: freeze records and validation code hash the files by root path, so a move would edit frozen code. The manifest indexes each file's experiment and role instead |
> | 4 Research questions | ✅ answered in `RLM_EXPERIMENTS.md` |
> | 5 Tag | ✅ `phase3-final` |
>
> Re-validation at close found that `core.autocrlf` had checked research sources out with CRLF, which failed R2′'s and R2′b's raw-byte source check while the content was unchanged. `.gitattributes` now checks the research sources and the Meridian relation schema out with LF on every platform. `python scripts/replay_all.py --replay` passes all nine validate phases. Every replay or report file matches its committed copy, apart from timestamps, latencies and relver's hash-order-dependent claim trace. The manifest check reports 184 files and 0 mismatches. The test suite passes 137 tests.

**Goal:** freeze the research so product work can build on fixed findings.

**Main features**
- Complete `RLM_EXPERIMENTS.md` and a reproducibility package.
- Final research claims answered.

**Steps**
1. Update `RLM_EXPERIMENTS.md`: all results, commit hashes, dataset versions/hashes, model and provider details, methodology, deviations from preregistration, threats to validity, final architecture comparison.
2. Reproducibility package: one script per experiment replay, frozen configs, datasets, scorers, `requirements` / `poetry.lock`, setup steps, result manifest with hashes.
3. Move experiment outputs out of the repo root (e.g. `results/phase2/`, `results/phase3/`) **only via a new commit that updates every path reference**. Frozen files keep their content and hashes.
4. Answer the final research questions:
   - What does hybrid retrieval add over vector?
   - What does graph retrieval add?
   - What does RLM add over single-pass?
   - How does it handle missing evidence and wrong relations?
   - What does relation verification prevent?
   - What does it cost in latency and tokens?
   - What is still unresolved?
5. Tag the release `phase3-final`.

**Done when:** Phase 3 is frozen, documented and reproducible from the repo alone.

**Usage cost:** low (writing only).

> **Shortcut option:** if usage is tight, skip R3/R4/R6 and close Phase 3 now on R1–R2′b, listing generalisation and retrieval failure as unvalidated limitations. This saves most of the research cost but weakens the claims.

---

## Part B — Product development

### Stage 7 — Architecture and engineering foundation

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage7-foundation`.
>
> | Step | State |
> |---|---|
> | 1 Cleanup | ✅ Untracked 45 `__pycache__` files, the root `node_modules` lock, `backend.log` and `*_output*.txt`, and ignored them. Untracked the personal and third-party PDFs in `vector_db/books/` (local copies kept). **The repository is public and these PDFs are still in git history**: removing them needs a history rewrite and a force push, which the owner must decide. The root scratch scripts moved to `scripts/legacy/` |
> | 2 Module review | ✅ [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §2 classifies every module as reusable, research-only, duplicate or legacy (`vector_db/vector*.py` and root `hybrid_retrieval.py`/`main.py` are duplicates of `app/`) |
> | 3 Architecture doc and ADRs | ✅ Boundaries and interfaces in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §3. ADRs: [0001](docs/adr/0001-research-code-boundary.md) frozen research code is imported read-only; [0002](docs/adr/0002-metadata-store.md) SQLite first, then Postgres for multi-user; [0003](docs/adr/0003-graph-store.md) keep NetworkX; [0004](docs/adr/0004-ingestion-execution.md) asynchronous ingestion with an in-process worker; [0005](docs/adr/0005-configuration.md) environment-only configuration |
> | 4 Configuration | ✅ [app/config.py](app/config.py): 25 validated settings with dev / test / prod profiles, `.env` plus environment. Covers provider, model, embedding model and dimension, store paths, chunking, top-K, depth, RLM bounds, token limit, timeouts, verifier flag, research-routes flag and CORS. Every one is in [.env.example](.env.example) (enforced by a test). Defaults equal the frozen research configuration |
> | 5 Foundation | ✅ JSON or text logging with request ids, access logs, `X-Request-ID`. `/health` (liveness) and `/ready` (readiness, 503 with the failing checks). One error schema. `REQUEST_TIMEOUT_S` returns 504. `ruff` lint and format. [GitHub Actions](.github/workflows/ci.yml): lint, pytest, research manifest, frontend build |
>
> **Fixed along the way:**
> - `Dockerfile.backend` copied `.env`, with its keys, into the image. That line is removed, and `.dockerignore` now excludes `.env`, the PDFs and the research artefacts.
> - The image could not start, because `app/routers/rlm.py` imports `benchmark.py`, which the image does not contain. Research routes are now behind a flag that is off in the image and outside dev.
> - PDF upload allowed path traversal. Names are now reduced to a bare `.pdf` name, and size is capped by `MAX_UPLOAD_MB` (413).
> - `test_api_compliance.py` deleted the developer's `db/chroma_db_service`. It now uses temporary stores, and its outdated hybrid-result assertions follow the pipeline 2.0 contract.
> - `/rlm/status` looked up `GOOGLE_API_KEY` for Groq.
>
> **Verified:**
> - 167 tests pass (previously 137 plus 1 failing file).
> - `ruff` is clean, and the frontend builds.
> - Under `APP_ENV=prod` the app starts from configuration alone, `/ready` returns 200, and no `benchmark` or `rlm` module is imported.
> - `scripts/replay_all.py --replay` still passes after the reformat of `app/service.py` and `graph_db/`, which the frozen reproduction checks exercise.
>
> **Completed after review (2026-12-05):**
> - `VERIFIER_ENABLED` is wired: [app/answer_checks.py](app/answer_checks.py) runs gate → relver-1.1 → amb-1.0 → cf-1.1 on every `/rlm/ask` answer (per-request override `checks`). The response carries `raw_answer` and a `checks` record; a corpus without a relation schema reports `applied: false` with the reason.
> - `LLM_TIMEOUT_S` is wired: each model call is bounded by an app-level guard (the research providers are frozen) and a timeout returns 504. `LLM_REASONING_EFFORT` is passed to providers that support it.
> - 189 tests pass, `ruff` is clean.

**Goal:** separate research code from the application, and give the app a clean, configurable base.

**Main features**
- Clear service boundaries: API, ingestion, parser, chunking, embedding, vector store, graph, retrieval, RLM, verification, answer, evaluation, storage.
- Environment-based configuration (dev / test / prod).
- Logging, health checks, CI.

**Steps**
1. **Repository cleanup** (new commits only; nothing frozen changes):
   - Remove committed `__pycache__/`, `node_modules/`, `*.log`, and `*_output*.txt` files; add them to `.gitignore`.
   - Move root scratch scripts (`debug_pipeline.py`, `final_test.py`, `demo_persistence.py`, `devforge_test_case.py`, `test_*.py` in the root) into `scripts/` or `tests/`, or delete them.
   - Remove personal and private documents from `vector_db/books/` (resumes, invoice). If the repo is public, check whether they are still in git history.
2. Review `app/main.py`, `app/service.py`, `app/vector_db.py`, `graph_db/graph_db.py`, `rlm/loop.py`, `rlm/providers.py`, the frontend, and Docker/Nginx. Classify each module as reusable, research-only or duplicate (for example `vector_db/vector.py` vs `vector1.py`, root `hybrid_retrieval.py` vs `app/service.py`).
3. Write an architecture doc with module boundaries and interfaces (an ADR for each major choice: Postgres or SQLite, NetworkX or a graph DB, sync or async ingestion).
4. Configuration via environment variables: provider, model, embedding model and dimensions, Chroma path, graph path, chunk size and overlap, top-K, RLM iteration limit, token limits, verifier feature flag. Extend `.env.example`; never commit secrets.
5. Foundation: structured logging with request IDs, `/health` and `/ready`, a consistent error schema, timeout policy, `ruff` + formatter, GitHub Actions running `pytest` and the frontend build.

**Done when:** the app runs from configuration alone, without benchmark code, and CI passes.

---

### Stage 8 — Document ingestion pipeline (first major product milestone)

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage8-ingestion`. Design and API: [docs/INGESTION.md](docs/INGESTION.md).
>
> | Step | State |
> |---|---|
> | 1 Upload | ✅ `POST /documents` (202 + job). Extension whitelist and content sniffing (415), size cap (413), bare file names, original stored per KB, SHA-256 duplicate detection (200, `duplicate: true`; also a DB constraint). Knowledge bases with `/knowledge-bases`. SQLite metadata store with migrations behind repositories (ADR-0002) |
> | 2 Parsing | ✅ PDF (pypdf: pages, outline / numbered / upper-case headings, column-aligned tables, metadata title), DOCX (stdlib: heading styles, tables, page breaks, core title), Markdown, TXT. No text: the job fails with an explicit error. OCR deferred |
> | 3 Chunking | ✅ Section-bounded, size and overlap from settings, sentence then word splitting, tables by rows with header, stable ids, empty and duplicate chunks dropped; offsets point into the document text. Tested on short, long and single-token documents |
> | 4 Embedding | ✅ Research model, batched; one Chroma collection per KB recording model and dimension; mixing models refused; dimension checked; throughput recorded per job (≈112 chunks/s on CPU; 40-page PDF in 4.2 s) |
> | 5 Graph | ✅ Rule extractor (identifiers, typed names, verb-phrase relations, `co_mentioned`) and optional LLM extractor. Normalised names, deterministic entity and relation ids, every relation tied to its chunk and evidence sentence, deduplicated. relver-style endpoint check stored as `verification`, separate from `confidence`. Chunks carry their typed relations (R3); identifier mentions form the exact-ID index, `GET /knowledge-bases/{id}/lookup` (R4) |
> | 6 Lifecycle | ✅ Job states, `GET /jobs/{id}`, history, retry (failed only), re-ingest when parser / chunker / embedding / extractor versions change (or forced), delete that removes only the edges whose evidence is gone. In-process worker (ADR-0004) with crash recovery; idempotent runs. `/ready` reports schema version, waiting jobs and worker |
> | 7 Tests | ✅ 27 unit tests and 13 end-to-end tests, including upload PDF → chunks → Chroma → graph with the real embedding model, the API, and the worker thread. 229 tests pass in total; `ruff` clean |
>
> The application image still imports no research code (`rlm/`, `benchmark.py`); the identifier patterns are copied from idx-1.1 and a test keeps them identical.

**Goal:** users upload their own documents and get a persistent, searchable vector + graph knowledge base.

**Main features**
- Upload of PDF, DOCX, TXT and Markdown, with validation and job status.
- Parsing that keeps headings, page numbers and tables.
- Stable chunk IDs with provenance (document, page, section).
- Embeddings stored in ChromaDB per knowledge base.
- Entity and relation extraction into the graph, with source provenance.
- Lifecycle: status, retry, delete, re-ingest.

**Steps**
1. **Upload:** `POST /documents` with extension and MIME checks, size limit, unique document ID, original file stored, metadata stored, duplicate detection by content hash, job record.
2. **Parsing:** PDF (pypdf / pdfplumber), DOCX, TXT, MD; keep headings, pages and tables; extract title and metadata; report extraction failures rather than storing empty text. OCR for scanned PDFs as a separate, later capability.
3. **Chunking:** normalise whitespace; respect paragraph and heading boundaries; configurable size and overlap; stable chunk IDs (`doc_id` + offset hash); skip empty chunks and remove duplicates; test on long and short documents.
4. **Embedding:** reuse the current model; batch requests; check dimensions; record the model version on the collection; refuse to mix models in one collection; measure throughput.
5. **Graph construction:** extract entities and typed relations per chunk; normalise names; stable entity IDs; each edge linked to its source chunk; deduplicate; validate against source text using `relver`-style checks; store extraction confidence separately from verification status. **Required by R3:** every chunk must carry its typed relations at retrieval time. Without them, D left 4/8 multi-procedure answers silently incomplete, and the loop cannot rebuild the relations from text search.
6. **Lifecycle:** job states `pending`, `processing`, `completed` and `failed`; status endpoint; retry; deleting a document removes its chunks and embeddings and only the graph edges whose evidence is gone; re-ingest when the parser or embedding version changes; keep processing history.
7. Tests for each step plus one end-to-end test: upload PDF → chunks → Chroma → graph.

**Done when:** a user can upload supported files and reliably get a persistent vector + graph knowledge base.

---

### Stage 9 — Retrieval engine

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage8-ingestion`. Design, API and measurements: [docs/RETRIEVAL.md](docs/RETRIEVAL.md).
>
> | Step | State |
> |---|---|
> | 1 Vector | ✅ Query embedded with the KB's model (mismatch refused, 409), top-k from the KB's Chroma collection with similarity, metadata and source; filter by KB and document; only completed documents; empty KB or filter returns no evidence and a warning; every step timed |
> | 2 Graph | ✅ Chunk graph projected from typed relations (A states `s -[r]-> o`, B mentions `o`), relation direction kept, every edge carries relation, evidence, confidence and verification; `verified_only` and `min_confidence` filters. Graph mode seeds from query entities (exact identifiers, whole-word names); no seed means no evidence and a warning. Depth ≤ 3, node budget, per-node edge budget, `truncated` reported |
> | 3 Hybrid | ✅ Frozen `no_hop0_graph` re-implemented in `app/retrieval/fusion.py` (no research import); deduplicated, stable ranking; per-candidate vector part, graph part, penalty and final score; path of edges from the seed; source (document, file, page, section, offsets) and the chunk's relations. Exact-ID chunks added after the ranking (R7/R8 idx), never reordering it |
> | 4 Diagnostics | ✅ `POST /retrieval/debug` (seeds, traversed edges, every scored candidate, final ranking), `GET /retrieval/config`, `timings_ms` per step. Latency on a 40-page KB with the real model: hybrid p50 23 ms, p95 26 ms (`scripts/retrieval_latency.py`); KB chunk graph cached per document versions; `gc.freeze()` after startup removed ~120 ms GC pauses |
> | 5 Tests | ✅ No relevant result, multi-hop (hop-1 chunk reached through `serves` with its path), conflicting documents (both returned with sources; document filter), exact IDs, unfinished documents, edge filters, cache equivalence and invalidation, API. 300 random-graph cases equal the research scorer. **Regression: Meridian 60/60 and Northvale 44/44 queries return exactly the frozen evidence** (ids, order, hops, texts) |

**Goal:** turn the frozen research retrieval into a configurable production service.

**Main features**
- Vector, graph and hybrid retrieval, filtered by knowledge base.
- The frozen Phase 1 fusion as the default.
- Traceable evidence: scores, sources, vector or graph origin.
- A debug endpoint for developers.

**Steps**
1. **Vector:** embed the query, top-K from Chroma with scores and metadata, filter by knowledge base and document, handle empty results, record timing.
2. **Graph:** resolve query entities to seed nodes; depth, node and edge limits; preserve edge direction and provenance; handle missing seeds; no unbounded traversal.
3. **Hybrid:** combine candidates with the frozen `no_hop0_graph` fusion; deduplicate; rank; keep per-candidate vector/graph contribution; return evidence with source references.
4. **Diagnostics:** `/retrieval/debug` showing chunks, nodes, edges, scores and final ranking; latency metrics.
5. Tests: no relevant result, multi-hop, conflicting documents. Regression check: the 60 Meridian queries return the same evidence as the frozen config.

**Done when:** retrieval returns relevant, traceable evidence with stable ranking and predictable latency.

---

### Stage 10 — RLM reasoning engine

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage10-rlm-kb` (merged to `main` module by module). Design, API, limits and results: [docs/REASONING.md](docs/REASONING.md).
>
> | Step | State |
> |---|---|
> | 1 Providers | ✅ `app/llm/providers.py`: Groq, Ollama, mock; health; timeouts and retries on transient errors; per-minute rate limits waited up to a budget, daily quota stopped at once; context-window errors; malformed replies; fallback provider (another account or provider); usage per call |
> | 2 Loop | ✅ `app/reasoning/loop.py`: loop 1.7 templates byte for byte; steps, retrievals, evidence, input and output token limits; repeated searches blocked; malformed output handled; clean stop, safe stop with a reason |
> | 3 Grounding | ✅ cited Links targets fetched, failed fetches recorded and not used as proof; graph links verified against source text by relver; evidence per step |
> | 4 Answers | ✅ `POST /answers`: citations per sentence (document, page, section, quote), facts apart from uncertain sentences, multi-document answers grouped per document, conflicts and ambiguity stated, abstention with a reason; model failures mapped to 429/504/503/502/413 |
> | 5 Verification | ✅ `app/reasoning/checks/`: gate, relver-1.1 (`RELATION_VERIFY`), amb-1.0, cf-1.1 ported; KB claim verdicts (supported / contradicted / unverified) from stored relations; contradicted claims dropped only if the rest is complete, else abstain; every decision recorded |
> | 6 Observability | ✅ every answer and model failure stored as a trace (migration 3): steps, searches, evidence ids, prompts, usage, check decisions, abstention reason, citations; `GET /traces`, `GET /traces/{id}` developer-only; structured logs without question or prompt text |
> | 7 Regression | ✅ offline: Phase 2 D episodes replayed through the product loop 60/60 identical; product checks equal the research checks on 192 recorded rows plus R7/R8 live rows, R2′b items still blocked. Live (Groq, Phase 2 D settings): **Meridian 60/60 correct** after checks, the Phase 2 D accuracy kept (loop alone 59/60; amb-1.0 completed item 31), `experiment_product_regression_live_groq.json` |


**Goal:** a bounded, observable production version of the research RLM loop, with relation verification behind a flag.

**Main features**
- Provider layer: Ollama locally, Groq or other hosted providers.
- The `SEARCH` / `ANSWER` loop with hard limits.
- Evidence grounding and citations.
- Abstention when evidence is insufficient.
- Relation verifier `relver-1.0` behind a feature flag.
- A per-request execution trace.

**Steps**
1. **Providers:** health check, timeouts, retry on transient errors, rate-limit handling, context-window errors, fallback provider, usage recording.
2. **Loop:** maximum iterations, maximum retrieval calls, input and output token budgets, block repeated identical searches, handle malformed model output, clean stop when evidence is sufficient, safe stop when it is not.
3. **Grounding:** fetch text for cited IDs; check they exist; detect failed fetches; keep graph links and source text distinct (an entity name is not proof of a relation); track evidence per step.
4. **Answers:** citations required for factual claims; multi-document answers; contradictions handled; abstain with a reason; facts kept separate from uncertainty.
5. **Verification (validated by R2′b):** feature flag `RELATION_VERIFY=on`; verify each edge in a multi-hop path; keep the statuses supported, contradicted, unverified and graph-only; drop contradicted claims only if the remaining answer is complete, otherwise abstain; record decisions; tests for every path.
6. **Observability:** log each step, search query, evidence ID, model usage, verification decision, abstention reason and final citation; developer-only trace endpoint.
7. Regression gate: the Meridian 60 queries keep the Phase 2 D accuracy (100%), and the R2′b items still block.

**Done when:** answers come from traceable evidence, within resource limits, and uncertainty is handled safely.

---

### Stage 11 — APIs and backend product features

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage11-api` (merged to `main` module by module). Reference: [docs/API.md](docs/API.md); OpenAPI at `/openapi.json`, `/docs`.
>
> | Step | State |
> |---|---|
> | 1 Knowledge bases | ✅ create, list (paged), get, update (name, description, answer settings used as defaults: request → KB → server), delete (documents, files, vectors, graph, traces, conversations, feedback; 409 while processing); documents listed per KB with status filter and paging; job status |
> | 2 Q&A | ✅ `POST /v1/kb/{id}/ask`: answer, citations, status (`answered`/`abstained`/`corrected`/`ambiguous`/`conflict`) and reason; conversation ids; safe context (a follow-up naming no KB entity gets the latest earlier question that does; earlier answers are never reused); SSE streaming of progress and the answer (no prompts or evidence text in progress) |
> | 3 History and feedback | ✅ messages store question, effective question, answer, citations, model, usage and trace id; `GET /v1/history`; thumbs up/down (one per caller); "report unsupported answer" with the claim; admin review queue with question, answer, citations and trace id |
> | 4 API quality | ✅ request and response schemas (typed OpenAPI; diagnostics stay open), API-key auth with admin/user roles (keys shown once, SHA-256 stored, revocable; bootstrap `ADMIN_API_KEY`; prod requires auth), users see only their own conversations, per-caller rate limits (all requests; model calls lower) with `Retry-After`, paging with totals, `/v1` prefix with deprecated aliases (`Deprecation`, `Link`), one error schema, an end-to-end workflow test over HTTP |
>
> Fixed along the way: lists ordered by millisecond timestamps broke ties on random ids, so same-millisecond rows (and the "latest" earlier question for follow-ups) came back in random order; ties now break on insertion order. A pushed commit (`06f66a10`) had one intermittent test failure from this; `a3859909` fixed it. 654 tests pass.
>
> Deferred by design: user accounts, passwords or OAuth, and per-user ownership of knowledge bases (Stage 13); a shared rate limiter for several instances (Stage 16).

**Goal:** expose the whole knowledge-base and question-answering workflow through stable, documented APIs.

**Main features**
- Knowledge-base and document CRUD.
- A question-answer API with citations, status and abstention reason.
- Conversations, history and feedback.
- Authentication, rate limits, versioning, OpenAPI docs.

**Steps**
1. **Knowledge bases:** create, list, get, update settings, delete; list, get and delete documents; ingestion job status.
2. **Q&A:** `POST /v1/kb/{id}/ask` returns the answer, citations, status (`answered` / `abstained`) and reason; conversation IDs; safe conversation context; optional streaming (SSE).
3. **History and feedback:** store questions, answers, citations and model/retrieval metadata; thumbs up/down; "report unsupported answer"; admin review list.
4. **API quality:** Pydantic request and response schemas, auth, authorisation, rate limiting, pagination, `/v1` prefix, OpenAPI docs, consistent errors, integration tests.

**Done when:** every main workflow can be completed through documented APIs.

---

### Stage 12 — Frontend application

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage12-frontend` (merged to `main` module by module). Guide: [Frontend/README.md](Frontend/README.md).
>
> | Step | State |
> |---|---|
> | 1 Foundation | ✅ `/v1` client (key, error decoding, upload progress, SSE reader), `GET /v1/me` so the UI shapes itself to role and server features, Connect page, app shell with knowledge-base switcher, shared components (stamp, empty, loading and error states, drawer, dialog, confirm, toasts), routing; research pages moved to `/lab` (admin), `TestRunner` removed; ESLint config and lint in CI |
> | 2 Dashboard | ✅ ask straight from the overview, recent questions, knowledge bases with counts, server health from `/ready`, a three-step start on an empty server |
> | 3 Knowledge bases | ✅ create, rename, delete (type the name to confirm), drag-and-drop upload with per-file progress and client-side type, size and empty checks, duplicate notice, live reading status, document passages, stated links and history, retry, re-read, remove, answer settings |
> | 4 Chat | ✅ streamed answers with a progress trail; sentences marked as stated (solid) or not stated (wavy) by a source; margin notes level with their sentence; a source drawer showing the passage in context with the backing sentences highlighted; status stamps with reasons; first draft of corrected answers; follow-ups; limiting the answer to chosen documents; stop; copy with sources; ratings (kept per caller); claim reports; history with filters |
> | 5 Admin/dev | ✅ passage search with score breakdown, map of named things and links with their sentences, review queue, access keys (shown once), traces with events and prompts, model usage and live check; role-gated, traces only with debug routes |
>
> Verified live (Groq, Meridian corpus of 9 documents and 166 passages, auth on and off) with Playwright: every page renders without console errors at 1440 px and 390 px. Also checked: wrong key, member versus admin menus, a key revoked while in use (back to Connect with the reason), rejected uploads, backend down behind the proxy, keyboard focus and Escape, and reduced motion.
>
> Fixed along the way:
> - The model sometimes copied evidence markers (`【1】`, `[1]`) into its answer. The citation step read them as numbers the answer stated, so a correct sentence was marked unsupported. Markers are now removed before the checks (`product-answers-1.1`).
> - Conversation messages now carry the caller's own rating and reports, so a rating survives a reload.
> - A proxy 5xx with no API error body is shown as "backend not reachable".
>
> 657 tests pass.

**Goal:** a usable product UI without developer tools.

**Main features**
- Auth screens, layout and navigation.
- Dashboard.
- Knowledge-base management with upload and status.
- Chat with citations and source viewer.
- Admin and developer views (retrieval inspector, graph explorer, RLM traces).

**Steps**
1. **Foundation:** reuse the existing Vite/React app; add routing for auth; loading and error states; shared components; an API client for the `/v1` endpoints.
2. **Dashboard:** counts of knowledge bases and documents, ingestion status, recent questions and activity, system status.
3. **Knowledge bases:** create, rename, delete, open; upload with progress; processing status and errors; document list and metadata; delete document. Turn the current `PDFUpload.tsx` into the persistent upload flow.
4. **Chat:** question input; answer rendering (streaming if built); citations that open the source with page or section; abstention and insufficient-evidence messages; history; copy; feedback.
5. **Admin/dev:** retrieval inspection (from `Search.tsx`), graph explorer (from `GraphView.tsx`), RLM trace (from `RLM.tsx`), model usage, job monitor, health; restricted to authorised roles. Remove `TestRunner.tsx` from the user build.

**Done when:** users can create knowledge bases, upload, ask questions and inspect evidence in the UI.

---

### Stage 13 — Storage, multi-user support and security

> **Status (2026-12-05): ✅ COMPLETE** on branch `stage13-security`, merged to `main` step by step. Policy: [docs/SECURITY.md](docs/SECURITY.md); data model: [ADR-0006](docs/adr/0006-users-workspaces-migrations.md).
>
> | Step | State |
> |---|---|
> | 1 Data model (`0e922569`) | ✅ Migration 8: users, workspaces, workspace members (viewer, editor, owner), sessions, audit events; knowledge bases owned by a workspace (names unique per workspace); each existing key gets a user and keeps working in the shared workspace; conversation and rating owners moved from key ids to user ids; foreign keys checked before each migration commits. SQLite stays; Postgres is Stage 16 |
> | 2 Accounts (`a650c9f9`) | ✅ Email and password (scrypt, password policy), sign-up behind `ALLOW_SIGNUP`, session tokens stored as SHA-256, sign-out, password change ends other sessions, lockout after repeated failures, sign-in rate limit; own access keys whose role never exceeds the person's; workspaces and members API; admin users API |
> | 3 Isolation (`9e0cbd57`) | ✅ One gate (`app/access.py`) on every route that names a knowledge base, document, job, conversation or message, through `/v1` and the old aliases: 404 outside the workspace, 403 for too low a role; lists filtered; the Phase 1 research routes admin-only; every 401 and 403 audited |
> | 4 Security (`76061232`) | ✅ Audit log endpoint; retrieved text neutralised before the model sees it and prompt echoes refused (`prompt_echo`); backup create, verify and restore with a SHA-256 manifest (`scripts/backup.py`) |
> | 5 Privacy (`453df323`) | ✅ No question, answer or document text in logs unless `LOG_CONTENT=true`; uvicorn access log off; retention purge at start and with `scripts/purge.py`; erasing a user with their keys, sessions, conversations, ratings and optionally personal knowledge bases; `docs/SECURITY.md` with the isolation statement |
> | 6 Frontend (`dd344d68`) | ✅ Sign-in page (email and password, sign-up, or access key), workspaces and members, account page with password and own keys, admin People and Audit log with retention purge; knowledge bases grouped by workspace; upload, rename and delete shown only to roles that may use them |
>
> Tests that attempt unauthorised access: `tests/test_isolation.py` runs every id-bearing route as an outsider (404, nothing changed), a viewer (403 on every change), an editor and a just-removed member. Also `test_accounts.py` (16), `test_security.py` (9: injection with an obedient mock model, backup round trip to a new location), `test_privacy.py` (5: log redaction, retention, erasure) and `test_workspaces_storage.py` (5: migration from a Stage 12 database). **699 tests pass**, `ruff`, ESLint and the frontend build clean.
>
> Fixed along the way: an upload without `kb_id` created the default knowledge base before validating the file; it now validates first. The first push of step 1 failed CI on formatting and was fixed in the next commit.
>
> Known limits (also in SECURITY.md): no single sign-on, email verification, multi-factor authentication or self-service password reset; address rate limits are per process; one instance with SQLite.

**Goal:** user data separated, protected and manageable.

**Main features**
- PostgreSQL (or SQLite to start) for metadata.
- Users, workspaces, roles, knowledge-base ownership.
- Isolation enforced in vector, graph and file access.
- Upload security, prompt-injection defence, audit logs, backups.

**Steps**
1. **Data model:** users, workspaces, knowledge bases, documents, chunks, jobs, conversations, messages, feedback; file storage layout; Chroma partitioning (one collection per knowledge base, or a metadata filter); graph partitioning per knowledge base; deletion and retention rules; migrations (Alembic).
2. **Isolation:** every retrieval filtered by authorised knowledge base; no cross-user vector search, graph traversal or document access; tests that attempt unauthorised access.
3. **Security:** upload validation, size limits, path-traversal protection, secrets kept in env/secret store, secure auth (hashed passwords or OAuth, JWT/session), authorisation checks, rate limits; never expose system prompts; treat retrieved text as untrusted (prompt-injection defence); model output can never bypass authorisation; audit logs; backup and restore procedure.
4. **Privacy:** log policy with no secrets or document bodies; deletion behaviour for documents and conversations; backup retention; an isolation statement.

**Done when:** no user can reach another user's documents, graph, retrieval results or conversations.

---

### Stage 14 — Testing and quality assurance

> **Status (2026-12-19): ✅ COMPLETE** on branch `stage14-testing`, merged to `main`.
>
> | Step | State |
> |---|---|
> | 1 Unit (`4133fa44`) | ✅ `tests/test_unit_edges.py` (17): text encodings, fenced code, setext headings, tables, blank PDF pages, encrypted, truncated and fake PDF and DOCX files, readiness with broken stores. CI fails under 93% coverage of `app/` (95.5%; Phase 1 research routers omitted) |
> | 2 Integration and end to end (`a4be7cbe`) | ✅ `tests/test_e2e_scenarios.py` (18) runs all eleven scenarios through `/v1` with auth on. The version scenario found a gap: a changed file sat next to its old version and contradicted it. **Document versions** added: migration 9, upload with `replaces=<id>`, the old version answers until the new one completes and is then removed |
> | 3 Backend ↔ frontend (`e929091d`) | ✅ `tests/test_frontend_contract.py`: every `/v1` call in the frontend (64) is a backend route. `scripts/e2e_smoke.py` + `Frontend/e2e/smoke.mjs`: Playwright signs in, creates a knowledge base, uploads, asks, opens the cited source, visits history, workspaces, account and audit; CI job `e2e` |
> | 4 Quality (`1633b6e6`, live run) | ✅ Product evaluation set `ashmere-water-v1` / `ashmere-q-1.0` (fictional water utility, 9 documents in three formats, 40 questions, a version replacement mid-run). Groq `gpt-oss-120b`: **27/40 correct, 1 unsafe**, no-evidence 6/6, evidence recall 0.88, citations 1.00, verifier precision 0.22 (7 correct drafts blocked), multi-hop 0/6, p50 7 s. Replay without relation verification: 31/40, 2 unsafe — owner decision. See [docs/EVALUATION.md](docs/EVALUATION.md) |
>
> Findings carried forward: relver-1.1 and the rule extractor do not transfer to table rows and copula sentences (R4 again); multi-hop retrieval stops one hop short on this corpus; the conflict check misses table-versus-prose conflicts; questions about one table cell miss the row. **811 tests pass** (95.5% coverage of `app/`), `ruff`, ESLint and the frontend build clean.

**Goal:** verify the whole application, not only the research modules.

**Main features**
- Unit, integration and end-to-end test suites in CI.
- A product evaluation dataset separate from Meridian.

**Steps**
1. **Unit:** parser, chunking, embedding, vector, graph, hybrid scoring, RLM decisions, verifier, citations, API validation.
2. **Integration:** upload → parse → chunk → embed → Chroma; extraction → graph; retrieval → RLM → verification → answer → citations; backend ↔ frontend.
3. **End-to-end scenarios:**
   - one PDF and a factual question
   - a cross-document question
   - a multi-hop question
   - a question with no evidence
   - conflicting documents
   - delete a document, then confirm it is gone from retrieval
   - updated document version
   - long document
   - malformed file
   - concurrent uploads and questions
   - provider outage
4. **Quality:** build a product evaluation set from real-style documents and questions; measure correctness, evidence precision and recall, citation correctness, abstention, verifier precision and recall, latency and tokens; version the results.

**Done when:** critical workflows pass automated tests and answer quality is measured independently of the benchmark.

---

### Stage 15 — Performance and cost

> **Status (2026-12-19): ✅ COMPLETE** on branch `stage15-performance`, merged to `main`. Numbers and method in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).
>
> | Step | State |
> |---|---|
> | 1 Ingestion (`5e535f9a`) | ✅ `scripts/perf_ingest.py`: 200-page PDF 4.17 s (48 pages/s), embedding 93% of the time, batch size no effect on CPU. **Vector reuse** for unchanged chunks (re-ingest and new versions): 200-page re-ingest 4.17 → 0.79 s. Model load 20 s, 452–558 MB |
> | 2 Query (`8a400c4f`) | ✅ `scripts/perf_query.py`: system work p50 17.4 ms / p95 29.5 ms per new question (was ~22 ms), 8.6 ms repeated; checks 0.4 ms. Collection-handle cache and a 512-entry query-vector LRU |
> | 3 Models and cost (`915c3d47`) | ✅ `QUESTION_MAX_INPUT_TOKENS` / `QUESTION_MAX_OUTPUT_TOKENS` cap each question; `LLM_PRICE_*_PER_MTOK` adds `cost_usd` to every answer (null when unset). gpt-oss-120b 27/40 (1 unsafe) vs 20b 24/40 (2 unsafe), ~760/110 tokens per question; 120b kept. $0.18–0.33 per 1000 questions at unverified listed prices |
> | 4 Load (`403615af`) | ✅ `scripts/load_test.py` on a real server, mock model at 1.5 s per call, unique questions: ~11 answers/s at 32 users, 0 errors up to 64. The upload route blocked the event loop; fixed (mixed ask+upload 0.36 → 2.32 answers/s). Hard-kill restart: 6/6 queued documents complete |
>
> Carried forward: one SQLite connection behind a lock is the main wait after the model; ingestion and questions share CPUs (run ingestion in a separate worker, Stage 16); no GPU or multi-process runs; prices to be checked against the provider's page. **835 tests pass** (95.6% coverage of `app/`).

**Goal:** known resource needs and cost per query at realistic load.

**Main features**
- Ingestion and query profiling.
- Model cost and quality comparison.
- Load tests.

**Steps**
1. **Ingestion:** batch embeddings, async workers, skip re-embedding unchanged chunks, profile parsing and graph construction, measure throughput on large files.
2. **Query:** measure vector, graph, fusion, generation and verifier latency; cap traversal and iterations; remove redundant calls; cache safe computations.
3. **Models:** Ollama vs hosted (quality, latency, cost); smaller models for sub-tasks; fallback provider; context-window monitoring; maximum cost per question.
4. **Load:** concurrent users, ingestion and questions; memory, CPU and GPU; Chroma and graph under load; recovery after restart.

**Done when:** performance, resource requirements and per-query cost are documented.

---

### Stage 16 — Deployment and operations

> **Status (2026-12-19): ✅ COMPLETE for the self-hosted container stack** on branch `stage16-deployment`, merged to `main`. Guides: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/OPERATIONS.md](docs/OPERATIONS.md).
>
> | Step | State |
> |---|---|
> | 1 Containers (`5d39b76b`) | ✅ Backend image rebuilt: Python 3.12 with the CI pins, embedding model baked in, app code only (the old image copied `vector_db/` with uploaded files), unprivileged, stores on `/data`. Frontend on unprivileged nginx with security headers. Compose: named volumes, health-gated startup, API not published, log rotation. `deploy/compose.https.yml` (Caddy) for HTTPS. `scripts/deploy_check.py` and `scripts/stack_test.py`; CI job `stack` |
> | 2 Environment and monitoring (`6e51ff05`) | ✅ `GET /v1/admin/metrics` (JSON, Prometheus); online backups `POST /v1/admin/backups` under the ingestion write lock, scheduled daily in the image; `scripts/monitor.py` alerts (exit code, webhook) |
> | 3 Release (`211cab72`) | ✅ Older code refuses a newer schema (`SchemaTooNew`); `/health` reports `APP_VERSION`; release and rollback procedure. Staging test: deploy, smoke, restart, crash, rebuild, backup, restore, version, monitor, provider outage, 13/13 |
> | 4 Operations | ✅ Runbook: alerts and first steps, API down, 5xx, slow answers, ingestion, model provider, disk, backups, restore, security incidents |
>
> Not done: deployment to a public host (needs the owner's domain and host account); Postgres and several API processes (ADR-0002/0004). **851 tests pass** (95.5% coverage of `app/`).

**Goal:** a stable, monitored, recoverable deployment.

**Main features**
- Production containers with persistence.
- HTTPS, secrets, monitoring, alerting, backups.
- A staging-to-production release process with rollback.

**Steps**
1. **Containers:** production Dockerfiles for frontend and backend; persistent volumes for Chroma, graph, Postgres and files; environment configuration; health checks; Nginx reverse proxy; restart tests.
2. **Environment:** choose a host; size RAM, CPU, disk (and GPU if running Ollama); domain and HTTPS; database backups; secrets; log collection; monitoring and alerting.
3. **Release:** staging deploy; migrations; smoke tests (upload, ask, citations, delete, auth, provider failure); release tag; production deploy; rollback instructions.
4. **Operations:** monitor API health, ingestion and model failures, latency, resources and storage growth; backups with a tested restore; incident runbook.

**Done when:** the product is deployed, monitored and recoverable.

---

### Stage 17 — Final documentation and release

> **Status (2026-12-19): ✅ COMPLETE** on branch `stage17-release`, merged to `main`, tagged `v1.0.0`.
>
> | Step | State |
> |---|---|
> | 1 Research (`abb3f32b`) | ✅ [docs/RESEARCH.md](docs/RESEARCH.md): problem, architectures, method, results, R1–R8, product evaluation, answers to the research questions, limitations, reproduction |
> | 2 Technical (`de5d4767`) | ✅ `arch_image/arch.png` redrawn from `arch.svg` (`scripts/render_arch.py`); [docs/SCHEMA.md](docs/SCHEMA.md) generated from the migrations and checked by a test; [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) with Ollama and Docker setup |
> | 3 Product (`57ccca64`) | ✅ [docs/USER_GUIDE.md](docs/USER_GUIDE.md), [docs/ADMIN_GUIDE.md](docs/ADMIN_GUIDE.md) with screenshots; demo video [docs/demo/gloss-demo.webm](docs/demo/gloss-demo.webm) recorded by `scripts/e2e_smoke.py --video` |
> | 4 Release | ✅ README "At a glance" (results, docs map, limitations), `LICENSE` (MIT, as the README stated), [CHANGELOG.md](CHANGELOG.md), version 1.0.0, tag `v1.0.0`. No GitHub release page: that needs a GitHub token |

**Goal:** another developer can understand, install, run, evaluate and extend the system.

**Main features**
- Research write-up.
- Technical docs.
- User and admin guides.
- README, demo, licence and versioned release.

**Steps**
1. **Research:** problem statement; vector, graph, hybrid and RLM explained; methodology; datasets; results tables; ablations; robustness findings; limitations; how retrieval, reasoning and verification differ; reproduction steps.
2. **Technical:** architecture diagrams (update `arch_image/arch.png`); ingestion, retrieval, RLM and verifier docs; API reference; database schema; environment, Ollama and Docker setup; troubleshooting.
3. **Product:** user guide, admin guide, how knowledge bases, upload, citations and abstentions work; demo workflow; short demo video.
4. **Release:** README update with screenshots, results summary, setup and limitations; licence; version tag; publish.

**Done when:** documentation lets a new developer install, run, evaluate and extend the system.

---

## Stage 18 — Final acceptance checklist

### Research
- [x] R2′-A decision documented (R2′b)
- [x] R3–R6 completed or explicitly closed with justification (and the missed targets closed by R7/R8)
- [x] Phase 1 and Phase 2 baselines preserved
- [x] Robustness hypotheses reported honestly (R1–R8, including those not met)
- [x] Research results reproducible from a documented package (`REPRODUCE.md`, `scripts/replay_all.py`, `results_manifest.json`)
- [x] Phase 3 formally closed (tag `phase3-final`)

### Core product
- [x] Document upload and parsing
- [x] Chunking and embedding
- [x] Persistent vector storage per knowledge base
- [x] Graph construction from uploaded documents
- [x] Hybrid retrieval as a service
- [x] RLM reasoning with limits
- [x] Evidence citations (research answer path; product path `POST /answers`, Stage 10)
- [x] Abstention (research answer path; product path, Stage 10)
- [x] Validated verification behind a flag (`VERIFIER_ENABLED`)

### Application
- [x] Knowledge-base management (API, Stage 11; UI, Stage 12)
- [x] Chat interface (Gloss, Stage 12)
- [x] Document and answer history (API, Stage 11)
- [x] APIs documented ([docs/API.md](docs/API.md), typed OpenAPI)
- [x] Authentication and authorisation (keys and roles, Stage 11; accounts, sessions, workspaces and KB ownership, Stage 13)
- [x] Multi-user isolation tested (`tests/test_isolation.py`, Stage 13)

### Production readiness
- [x] Automated tests pass in CI
- [x] Security tests pass (`test_security.py`, `test_accounts.py`, `test_privacy.py`, Stage 13)
- [x] Performance measured ([docs/PERFORMANCE.md](docs/PERFORMANCE.md), Stage 15)
- [x] Cost per query measured (`cost_usd` on each answer, per-question budgets, Stage 15)
- [ ] Deployment stable (container stack tested in staging and CI on every push to `main`; no public host yet, Stage 16)
- [x] Monitoring and backups configured (`/v1/admin/metrics`, `scripts/monitor.py`, daily backups with a tested restore, Stage 16)
- [x] Recovery procedure tested (backup, verify and restore round trip, `test_security.py`, Stage 13)

### Release
- [x] Research documentation complete ([docs/RESEARCH.md](docs/RESEARCH.md), Stage 17)
- [x] Technical documentation complete (architecture, API, schema, deployment, troubleshooting, Stage 17)
- [x] User guide complete ([docs/USER_GUIDE.md](docs/USER_GUIDE.md), [docs/ADMIN_GUIDE.md](docs/ADMIN_GUIDE.md), Stage 17)
- [x] README updated (release refresh, Stage 17)
- [x] Demo recorded ([docs/demo/gloss-demo.webm](docs/demo/gloss-demo.webm), Stage 17)
- [x] Versioned release published (tag `v1.0.0`, [CHANGELOG.md](CHANGELOG.md), Stage 17)

**33 / 34 complete.** Open: a stable public deployment (needs the owner's host and domain).

---

## Recommended order and usage cost

| Priority | Stages | Focus | Usage cost |
|---|---|---|---|
| 1 | 2 (R3) | Retrieval failures | Medium |
| 2 | 3 (R4) | Second corpus | High |
| 3 | 4–6 | R5 decision, R6, close Phase 3 | Low → medium |
| 4 | 7–8 | Cleanup, foundation, **ingestion** | Medium |
| 5 | 9–10 | Retrieval service, RLM + verifier | Medium |
| 6 | 11–13 | APIs, frontend, security | High |
| 7 | 14–15 | Testing, performance | Medium |
| 8 | 16–17 | Deployment, docs | Medium |
| 9 | 18 | Final acceptance | Low |

**Cheapest path to a working product:** close Phase 3 now (Stage 6 with stated limitations), then Stages 7 → 8 → 9 → 10. Ingestion (Stage 8) is the most important product milestone: a RAG product that only works on a preloaded benchmark corpus is not complete.
