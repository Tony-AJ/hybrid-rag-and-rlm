# 🧠 Hybrid RAG & RLM (Retrieve-and-Reason Language Model)

[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%200.111-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React%2018%20%2B%20Vite-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![ChromaDB](https://img.shields.io/badge/Vector%20Store-ChromaDB-orange?logo=databricks&logoColor=white)](https://www.trychroma.com/)
[![NetworkX](https://img.shields.io/badge/Graph%20Store-NetworkX%203.2-blue?logo=python&logoColor=white)](https://networkx.org/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-all--MiniLM--L6--v2-yellow)](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
[![Docker](https://img.shields.io/badge/Container-Docker%20Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-Pytest%20Passing-success?logo=pytest&logoColor=white)](https://pytest.org/)

Ask questions about your own documents and get answers where **every sentence is cited or marked as unsupported**. Documents become a knowledge base with both a vector index and a knowledge graph; a bounded **retrieve-and-reason loop (RLM)** searches them, a hosted or local model drafts the answer, and **deterministic checks** remove what the evidence doesn't support. The system retrieves and checks evidence; it does not train or fine-tune a model.

The project has two parts: a preregistered **research study** of vector, graph, hybrid and RLM architectures (Phases 1–3, R1–R8), and the **product** built from its results: the `/v1` API, the Gloss web app, multi-user workspaces, deployment and operations (Stages 7–17). Release **v1.0.0**.

## At a glance

![Gloss: a cited answer](docs/images/gloss-answer.png)

| Result | Value | Source |
|---|---|---|
| Hybrid vs vector retrieval (60 questions) | recall@5 0.633 vs 0.375; single-pass accuracy 93% vs 55% | [RESEARCH.md](docs/RESEARCH.md) |
| Hybrid + RLM loop | 60/60 correct; recovers 28/32 retrieval failures (single pass 16/32) | [RESEARCH.md](docs/RESEARCH.md) |
| With the answer checks | 0 unsafe answers on missing evidence and wrong graph edges; 173/192 good, 1 unsafe on all recorded rows | [RESEARCH.md](docs/RESEARCH.md) |
| Product evaluation (new corpus, 40 questions) | 27/40 correct, 1 unsafe, every no-evidence question abstained | [EVALUATION.md](docs/EVALUATION.md) |
| Cost and speed | ~760 input / 110 output tokens per question, $0.18–0.33 per 1000 questions (prices unverified), p50 7 s | [PERFORMANCE.md](docs/PERFORMANCE.md) |
| Quality gates | 852 tests, 95% coverage, browser smoke test and container staging test in CI | [CI](.github/workflows/ci.yml) |

**Documentation**

| For | Read |
|---|---|
| Using Gloss | [User guide](docs/USER_GUIDE.md) · [demo video](docs/demo/gloss-demo.webm) |
| Running a server | [Deployment](docs/DEPLOYMENT.md) · [Admin guide](docs/ADMIN_GUIDE.md) · [Operations runbook](docs/OPERATIONS.md) · [Security](docs/SECURITY.md) |
| Developers | [Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) · [Schema](docs/SCHEMA.md) · [Ingestion](docs/INGESTION.md) · [Retrieval](docs/RETRIEVAL.md) · [Reasoning](docs/REASONING.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [ADRs](docs/adr/) |
| Research | [Summary](docs/RESEARCH.md) · [full record](RLM_EXPERIMENTS.md) · [reproduce](REPRODUCE.md) · [product evaluation](docs/EVALUATION.md) · [performance](docs/PERFORMANCE.md) |

**Limitations.** The research corpora are synthetic and the cells are small; every result
uses one model (`gpt-oss-120b`). On real-style documents the relation check over-blocks facts
stated in tables or short "X is Y" sentences, and multi-step questions often stop one hop short
([EVALUATION.md](docs/EVALUATION.md)). One server process with SQLite; no public deployment yet
([DEPLOYMENT.md](docs/DEPLOYMENT.md#10-not-covered)). History and older sections below describe
the research platform as it grew; the guides above are current.

---

## 📑 Table of Contents

- [At a glance](#at-a-glance)
- [Complete System Architecture](#-complete-system-architecture)
- [Key Features](#-key-features)
- [Product Platform: Knowledge Bases, Retrieval and Answers](#-product-platform-knowledge-bases-retrieval-and-answers)
- [Hybrid Retrieval Pipeline 2.0](#-hybrid-retrieval-pipeline-20)
  - [Mathematical Scoring Formulation](#mathematical-scoring-formulation)
  - [Full Explainability & Decomposition](#full-explainability--decomposition)
- [RLM: Retrieve-and-Reason Loop Model](#-rlm-retrieve-and-reason-loop-model)
  - [The Multi-Hop Reasoning Loop](#the-multi-hop-reasoning-loop)
  - [Provider Support & Privacy Guardrails](#provider-support--privacy-guardrails)
  - [Deterministic Evaluation](#deterministic-evaluation)
- [Benchmarking & Fusion Ablation](#-benchmarking--fusion-ablation)
- [Interactive Frontend Studio](#-interactive-frontend-studio)
- [Complete REST API Reference](#-complete-rest-api-reference)
- [Quick Start & Installation](#-quick-start--installation)
  - [Option A: Docker Compose (Recommended)](#option-a-docker-compose-recommended)
  - [Option B: Local Development](#option-b-local-development)
- [Running Benchmarks, Ablations & Tests](#-running-benchmarks-ablations--tests)
- [Project Directory Structure](#-project-directory-structure)

---

## 🏗️ Complete System Architecture

The platform is designed around a **Dual-Store Hybrid Vector + Knowledge Graph Native Architecture** coupled with an auditable, bounded **Retrieve-and-Reason Loop Model (RLM)**.

---

### High-Level Architectural Diagram

![System Architecture](arch_image/arch.png)

---

### End-to-End Component & Data Flow Diagram

```mermaid
graph TB
    subgraph Client_Layer ["1. Client & Presentation Layer"]
        UI["React 18 + Vite Web Studio<br/>(Tailwind CSS, TanStack Query, vis-network)"]
        CLI["CLI & Automated Test Harnesses<br/>(scripts/legacy/devforge_test_case.py, pytest)"]
        External["External Applications / HTTP REST"]
    end

    subgraph Gateway_Layer ["2. API Gateway & Router Layer (FastAPI)"]
        Nginx["Nginx Reverse Proxy (:80 -> :8000)"]
        FastAPI["FastAPI Orchestration Gateway (:8000)"]
        R_Nodes["/nodes - Node Lifecycle CRUD"]
        R_Edges["/edges - Edge Relationship CRUD"]
        R_Search["/search - Vector, Graph & Hybrid Search"]
        R_PDF["/pdf - PDF Intake & Instant Search"]
        R_Graph["/graph - Complete Graph Topology Feed"]
        R_Stats["/stats - Telemetry & Database Counts"]
        R_RLM["/rlm - Reasoning Loop & Experiments"]
    end

    subgraph Ingestion_Layer ["3. Ingestion & Dual-Synchronization Pipeline"]
        RawDocs["Raw Documents / PDFs / Corpora"]
        Extractor["Text Extraction & Overlapping Chunking<br/>(Chunk: 1000 chars, Overlap: 100 chars)"]
        SyncEngine["ID Synchronization Engine<br/>(Enforces 1:1 ID parity across Vector & Graph)"]
    end

    subgraph Dual_Store_Layer ["4. Dual-Store Persistence Engine"]
        subgraph Vector_Space ["Vector Space (Semantic Store)"]
            Embedder["SentenceTransformers<br/>(all-MiniLM-L6-v2, 384-dim)"]
            Chroma[(ChromaDB Collection<br/>L2 Distance -> True Cosine Similarity)]
        end
        subgraph Graph_Topology ["Graph Topology (Relational Store)"]
            NX["NetworkX MultiDiGraph<br/>(Directed, Multi-Edge, Weighted)"]
            JSON_Store[("JSON Snapshot Store<br/>(Atomic file write & reload)")]
        end
    end

    subgraph Hybrid_Engine ["5. Hybrid Retrieval Engine (Pipeline 2.0)"]
        V_Search["Step 1: Top-K Vector Search<br/>(Cosine Similarity Seeding)"]
        G_Expand["Step 2: Multi-Source Directed BFS<br/>(max_depth=2, edge types, visited-once)"]
        Norm["Step 3: Min-Max Score Normalization<br/>(Vector scores scaled; graph-only preserved as null)"]
        Fusion["Step 4: Parameterized Split Fusion<br/>Score = α·norm_v + β·g - γ·(hop/max_depth)"]
        Ranker["Step 5: Explainable Ranking & Provenance<br/>(Itemized contribution breakdown & reasons)"]
    end

    subgraph RLM_Subsystem ["6. Bounded Retrieve-and-Reason Loop (RLM)"]
        FrozenRetriever["Frozen Retriever Binding<br/>(Auditable champion: no_hop0_graph)"]
        ReasonLoop["Iterative Reasoning Controller<br/>(Bounded: max_steps & max_retrievals)"]
        DecisionGate{"Evidence Complete?"}
        AnswerGen["Answer Synthesis<br/>(Grounded prompt template, hashed SHA-256)"]
        EvalEngine["Deterministic Evaluator<br/>(Regex entity extraction, gold answer matching)"]
    end

    subgraph Providers ["7. LLM Provider Abstraction Layer"]
        MockP["Mock Provider (Deterministic, Zero-API)"]
        GoogleP["Google Gemini (gemini-2.5-flash / 1.5-pro)"]
        AnthropicP["Anthropic Claude (claude-3-5-sonnet / haiku)"]
    end

    %% Client to Gateway
    UI <--> Nginx
    CLI <--> FastAPI
    External <--> Nginx
    Nginx <--> FastAPI
    FastAPI --> R_Nodes & R_Edges & R_Search & R_PDF & R_Graph & R_Stats & R_RLM

    %% Ingestion Flow
    RawDocs --> Extractor --> SyncEngine
    SyncEngine -->|Text + Embeddings| Embedder --> Chroma
    SyncEngine -->|Nodes + Typed Edges| NX <--> JSON_Store

    %% Search Execution Flow
    R_Search & R_PDF --> Hybrid_Engine
    V_Search --> Chroma
    G_Expand --> NX
    V_Search --> G_Expand --> Norm --> Fusion --> Ranker --> FastAPI

    %% RLM Reasoning Flow
    R_RLM --> ReasonLoop
    ReasonLoop <--> FrozenRetriever
    FrozenRetriever --> Hybrid_Engine
    ReasonLoop <--> DecisionGate
    DecisionGate -- "No (Needs Context)" --> ReasonLoop
    DecisionGate -- "Yes" --> AnswerGen --> EvalEngine --> FastAPI
    ReasonLoop <--> Providers
    AnswerGen <--> Providers
```

---

### Detailed Layer-by-Layer Architectural Breakdown

The system is organized into **8 decoupled, modular architectural layers**, ensuring strict separation of concerns, high maintainability, and end-to-end provenance:

| # | Architectural Layer | Primary Technology | Core Function & Responsibility |
| :-: | :--- | :--- | :--- |
| **1** | **Client & Presentation** | React 18, Vite, Tailwind CSS, TanStack Query | Interactive dashboards, node/edge CRUD modals, search weight tuning, interactive `vis-network` canvas, RLM laboratory, and automated test runners. |
| **2** | **Gateway & Routing** | FastAPI, Uvicorn, Nginx | Central HTTP router, lifespan startup caching (eliminating cold starts), CORS negotiation, error interception, and JSON contract enforcement. |
| **3** | **Ingestion & Sync** | Python, PyPDF, RegEx | Document ingestion, text normalization, overlapping character chunking (1000/100), and ID synchronization across vector and graph engines. |
| **4** | **Semantic Vector Store** | ChromaDB, LangChain, SentenceTransformers | Persistent vector embeddings (`all-MiniLM-L6-v2`), L2 distance to cosine transformation, and top-$K$ semantic candidate retrieval. |
| **5** | **Relational Graph Store** | NetworkX (`MultiDiGraph`), JSON Snapshotter | Directed multi-edge relational graph, edge weights $[0, 1]$, node attributes, multi-hop BFS traversals, and atomic JSON persistence. |
| **6** | **Hybrid Retrieval Engine** | Pipeline 2.0 (Custom Fusion Service) | Multi-source BFS expansion from vector seeds, min-max score normalization, split scoring arithmetic, distance penalties, and explainable audit trails. |
| **7** | **RLM Reasoning Engine** | Bounded Reasoning Loop (`rlm/loop.py`) | Multi-turn Retrieve-and-Reason loop, capped iterations, SHA-256 prompt hashing, and multi-provider execution (Mock, Google Gemini, Claude). |
| **8** | **Deterministic Evaluation** | Benchmark & Evaluation (`rlm/evaluate.py`) | Offline entity-extraction evaluation (procedure/policy/equipment codes), chunk-level recall, latency benchmarking, and token accounting. |

---

#### 1️⃣ Client & Presentation Layer (`Frontend/`)
- **React 18 + Vite**: High-performance Single Page Application (SPA) with lightning-fast Hot Module Replacement (HMR).
- **Tailwind CSS Design System**: Cohesive, modern UI with clear visual hierarchy, accessible contrast ratios, and clean layout patterns.
- **TanStack Query (React Query)**: Optimistic UI updates, automated background cache refetching, and query invalidation on database mutations.
- **`vis-network` Canvas**: Real-time interactive physics-driven visualization of the graph database with zoom, pan, node drag, and edge-weight-dependent line thickness.
- **Integrated Test Runner**: In-browser execution suite executing the full 12 DevForge verification tests with real-time pass/fail indicators.

#### 2️⃣ API Gateway & Orchestration Layer (`app/`)
- **FastAPI Engine**: Fully asynchronous ASGI web gateway exposing strict Pydantic schemas.
- **Lifespan Startup Management**: Preloads the `sentence-transformers` neural model and initializes ChromaDB collections at container boot, completely preventing request-time race conditions and cold-start spikes.
- **Modular Routers**:
  - `nodes.py`: Node creation, inspection, text/metadata updates, and cascading deletion.
  - `edges.py`: Directed relationship creation, weight adjustments, and edge deletion.
  - `search.py`: Vector search, graph BFS search, and Pipeline 2.0 hybrid search.
  - `pdf.py`: Multipart PDF upload, chunking, sequential linking, and immediate query execution.
  - `graph.py`: Complete graph serialization for visualizer rendering.
  - `stats.py`: Real-time telemetry reporting node counts, edge counts, and document totals.
  - `rlm.py`: Multi-step reasoning loops, benchmark datasets, and recorded ablation experiments.
- **Nginx Reverse Proxy**: Fronts the application in production Docker deployments, terminating HTTP, handling SPA client-side routing fallbacks, and proxying `/api/` traffic.

#### 3️⃣ Ingestion & Dual-Synchronization Pipeline (`ingest_data.py`)
- **ID Parity Protocol**: For hybrid retrieval to work, document IDs **must match identically** between vector collections and graph nodes. The ingestion pipeline guarantees that a chunk identified as `chunk_4` in ChromaDB corresponds exactly to node `chunk_4` in NetworkX.
- **Recursive Overlapping Chunking**: Large documents and PDFs are split into 1,000-character fragments with a 100-character sliding overlap window to preserve boundary context.
- **Sequential Passage Linking**: Consecutive chunks within a source document are automatically wired in the graph using directed `next_chunk` edges, enabling natural narrative and procedural traversal.

#### 4️⃣ Semantic Vector Database Layer (`app/vector_db.py`)
- **Embedding Generation**: Local execution of `all-MiniLM-L6-v2` generating 384-dimensional dense semantic vectors. Fast inference with zero external API dependencies.
- **ChromaDB Vector Store**: Local persistent ChromaDB instance with telemetry explicitly disabled for privacy.
- **Distance Conversion**: ChromaDB returns squared L2 distances ($d_{\text{L2}}^2$). The vector service mathematically maps this to true cosine similarity:
  $$\text{Cosine Similarity} = 1 - \frac{d_{\text{L2}}^2}{2}$$
- **Metadata Filtering**: Supports attribute-level filtering during vector search (e.g. `{ "category": "database" }`).

#### 5️⃣ Relational Graph Database Layer (`graph_db/`)
- **NetworkX MultiDiGraph**: Directed multigraph supporting multiple typed edges between the same pair of nodes (e.g., `doc1` $\xrightarrow{\text{references}}$ `doc2` and `doc1` $\xrightarrow{\text{extends}}$ `doc2`).
- **Edge Weight Modeling**: Edges store continuous relationship strengths in the range $[0.0, 1.0]$.
- **Atomic JSON Persistence**: Persists all nodes, edges, attributes, and adjacency lists into an atomic JSON snapshot (`db/graph_data.json`) with automated background sync.
- **Graph Traversal Operations**: Efficient breadth-first search (BFS) algorithms supporting path reconstruction, edge type filtering, and hop-level tracking.

#### 6️⃣ Hybrid Retrieval Engine (`app/service.py`)
- **Seed Retrieval**: Vector search retrieves top-$K$ semantic candidates.
- **Multi-Source BFS Expansion**: Initiates concurrent BFS exploration from all vector seeds up to `max_depth` (default 2), expanding context to neighboring nodes.
- **Min-Max Score Normalization**: Scales raw cosine similarity scores within the query's candidate set. Critically, **graph-only nodes are never assigned fake vector scores**; they retain `null`, preserving mathematical truth.
- **Split Scoring Formulation**:
  - Vector-hit nodes: $\text{Score} = \alpha \cdot \hat{s}_v + \beta \cdot g - \gamma \cdot \left(\frac{\text{hop}}{\text{max\_depth}}\right)$
  - Graph-only nodes: $\text{Score} = \beta \cdot g - \gamma \cdot \left(\frac{\text{hop}}{\text{max\_depth}}\right)$
- **Auditable Provenance**: Every retrieved node returns its complete decomposition, rank, vector rank, graph rank, hop distance, and incoming edge types.

#### 7️⃣ Bounded Retrieve-and-Reason Subsystem (`rlm/`)
- **Multi-Hop Reasoning Controller**: Designed specifically to answer complex questions that single-pass RAG fails to resolve (e.g. "What maintenance procedure fixes the transmission error caused by fault code X?").
- **Strict Bounded Execution**: Both step iterations (`max_steps`) and retrieval operations (`max_retrievals`) are capped to prevent infinite loops and runaway API expenditures.
- **Prompt Template Hashing**: All system prompt templates (`DECIDE_TEMPLATE`, `ANSWER_TEMPLATE`) are hashed via SHA-256 into the execution record. Any prompt adjustment is permanently recorded in benchmark logs.
- **Provider Abstraction**: Unified provider interface supporting `mock` (zero-cost offline testing), `google` (Gemini 2.5 Flash / 1.5 Pro), and `anthropic` (Claude 3.5 Sonnet / Haiku).
- **Corporate Privacy Firewall**: Documents tagged under corporate or personal collections (`production-uploads-v1`) are strictly blocked by runtime guardrails from dispatch to hosted cloud LLMs.

#### 8️⃣ Deterministic Evaluation & Benchmarking (`benchmark.py`, `rlm/evaluate.py`)
- **Scientific Validity Enforcement**: Benchmarks bind directly to corpus digests. If node IDs collide or corpus contents mutate, benchmarks halt rather than generating inaccurate metrics.
- **Deterministic Accuracy Scoring**: Answers are scored without stochastic LLM judges by testing extracted entity sets (e.g., procedure codes `MP-\d{3}`, equipment codes `TX-\d{3}`, policy codes `PL-[A-L]`) against ground-truth labels.
- **Comprehensive Quality Metrics**: Precision@K, Recall@K, MRR (Mean Reciprocal Rank), NDCG@K (Normalized Discounted Cumulative Gain), chunk-level evidence coverage, retrieval latency, and token consumption.

## ✨ Key Features

- **Native Dual-Database Architecture**: Synchronized document IDs across ChromaDB vector space and NetworkX graph topology.
- **Explainable Pipeline 2.0**: Every retrieved document returns an itemized audit trail: vector similarity, normalized vector score, graph connectivity, distance penalty, vector contribution, graph contribution, and traversal hops.
- **Dynamic PDF Pipeline**: Upload any PDF document to automatically extract text, generate overlapping chunks, link sequential passages with `next_chunk` graph edges, compute vector embeddings, and immediately perform hybrid search.
- **Interactive Graph Visualizer**: Physics-driven graph canvas with node inspection, edge weight thickness, drag/zoom/pan, and real-time auto-refresh on mutations.
- **Answers over Your Documents**: Upload documents into knowledge bases and ask questions; answers come with citations (document, page, section, quote), facts separated from uncertain statements, relation verification, ambiguity and conflict handling, and a full trace.
- **Bounded Retrieve-and-Reason Loop (RLM)**: Iterative evidence-gathering loop that stops as soon as sufficient evidence is found or pre-configured step/retrieval caps are reached.
- **Strict Benchmarking & Fusion Ablation**: Ground-truth datasets (`meridian-transit-v1`, `romeo-and-juliet-summary-v1`) scored against NDCG@5, MRR, Recall@5, Precision@5, and mean latency.
- **Docker Compose Ready**: One-command deployment with Nginx frontend proxying to the FastAPI backend.

---

## 📚 Product Platform: Knowledge Bases, Retrieval and Answers

The research system above is frozen. The product path (`app/ingestion`, `app/retrieval`, `app/llm`, `app/reasoning`) re-implements it over uploaded documents and imports nothing from `rlm/` or `experiments/` ([ADR-0001](docs/adr)). Regression tests prove it gives the research results.

| Stage | What it does | Docs |
|---|---|---|
| 7 Foundation | settings and validation (`app/config.py`, `.env.example`), structured JSON logs with request ids, consistent error bodies, health and readiness, CI | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| 8 Ingestion | knowledge bases; PDF, DOCX, Markdown and text upload; validation, background jobs with retry; chunking with page and section; embeddings per KB (Chroma); entities and typed relations with evidence sentences and verification (SQLite) | [docs/INGESTION.md](docs/INGESTION.md) |
| 9 Retrieval | vector, graph and hybrid retrieval per KB with the frozen `no_hop0_graph` fusion, exact-ID matches, filters, score breakdown, paths and sources; Meridian 60/60 and Northvale 44/44 return the frozen evidence | [docs/RETRIEVAL.md](docs/RETRIEVAL.md) |
| 10 Reasoning | bounded SEARCH/ANSWER loop over a KB, with Groq, Ollama or mock providers and a fallback; answer checks (evidence gate, relation verification, ambiguity, conflicts); cited facts kept apart from uncertain sentences; per-answer traces | [docs/REASONING.md](docs/REASONING.md) |
| 11 API | `/v1` API: knowledge-base management with answer settings, conversations with safe follow-up context and streaming, history, ratings and unsupported-answer reports with an admin review queue, API keys with roles, rate limits, typed OpenAPI | [docs/API.md](docs/API.md) |
| 12 Frontend | Gloss web app on `/v1`: connect with a key, knowledge bases and uploads with live status, streamed answers with marked sentences, margin sources and a source drawer, follow-ups, map, passage search, history, ratings and reports, admin review, keys and traces | [Frontend/README.md](Frontend/README.md) |
| 13 Security | people with email and password (scrypt, sessions, lockout), workspaces with viewer, editor and owner roles, knowledge bases owned by a workspace and isolated on every route, audit log, prompt-injection defence for retrieved text, log redaction, retention and purge, user erasure, backup and restore | [docs/SECURITY.md](docs/SECURITY.md) |
| 14 Testing | unit, integration and end-to-end suites (all eleven roadmap scenarios via `/v1`), a browser smoke test in CI, a 93% coverage floor, and a product evaluation set separate from the research benchmark | [docs/EVALUATION.md](docs/EVALUATION.md) |
| 15 Performance | ingestion and query profiles, vector reuse for unchanged chunks, query caches, per-question token budgets and a cost estimate on every answer, a load test with restart recovery | [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| 16 Deployment | production containers, HTTPS, metrics and alerting, online and scheduled backups with a tested restore, staging test in CI, release and rollback procedure, incident runbook | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/OPERATIONS.md](docs/OPERATIONS.md) |

### Ask a question over your documents

```bash
# 1. Create a knowledge base and upload a document (processed in the background)
curl -X POST localhost:8000/v1/knowledge-bases -H 'Content-Type: application/json' -d '{"name": "ops"}'
curl -X POST localhost:8000/v1/documents -F kb_id=kb_… -F file=@manual.pdf
curl localhost:8000/v1/documents/doc_…            # status: pending -> processing -> completed

# 2. Retrieve evidence (no model)
curl -X POST localhost:8000/v1/retrieval/search -H 'Content-Type: application/json' \
     -d '{"kb_id": "kb_…", "query": "Which procedure applies to the TX-440?"}'

# 3. Ask in a conversation (needs LLM_PROVIDER=groq and GROQ_API_KEY, or ollama)
curl -X POST localhost:8000/v1/kb/kb_…/ask -H 'Content-Type: application/json' \
     -d '{"question": "Which procedure applies to the TX-440?"}'
# follow-up in the same conversation
curl -X POST localhost:8000/v1/kb/kb_…/ask -H 'Content-Type: application/json' \
     -d '{"question": "And its rating?", "conversation_id": "conv_…"}'
```

With `AUTH_ENABLED` on, add `-H "Authorization: Bearer $KEY"` to each call.

An answer returns:

- `status`: `answered`, `abstained`, `corrected`, `ambiguous` or `conflict`, with a `reason`;
- `facts`: sentences that the cited chunks state;
- `uncertain`: sentences no chunk states, each with a `why`;
- `citations`: document, page, section and quote for each cited chunk;
- `documents` and `multi_document`;
- the record of every check, loop usage, and an `answer_id`.

With developer routes on, the full trace is at `GET /traces/{answer_id}`.

### Product endpoints (`/v1`, full reference in [docs/API.md](docs/API.md), live in `/docs`)

| Method | Path | Purpose |
|---|---|---|
| POST / GET / PATCH / DELETE | `/v1/knowledge-bases`, `/v1/knowledge-bases/{id}` | knowledge bases with answer settings; delete removes everything in them |
| GET | `/v1/knowledge-bases/{id}/documents`, `/graph`, `/lookup?identifier=` | documents (paged), entities and relations, exact-identifier index |
| POST / GET / DELETE | `/v1/documents`, `/v1/documents/{id}` | upload (202), status, delete |
| GET / POST | `/v1/documents/{id}/chunks`, `/history`, `/retry`, `/reingest`; `/v1/jobs/{id}` | chunks, job history, recovery |
| POST | `/v1/retrieval/search` | ranked, traceable evidence (no model) |
| POST | `/v1/kb/{id}/ask` | question in a conversation: answer, citations, status, reason; follow-ups; `stream: true` for Server-Sent Events |
| POST | `/v1/answers` | one-off answer, not stored |
| GET / PATCH / DELETE | `/v1/conversations`, `/v1/conversations/{id}` | the caller's conversations and messages |
| GET | `/v1/history`, `/v1/messages/{id}` | the caller's questions and answers |
| POST | `/v1/messages/{id}/feedback`, `/v1/messages/{id}/report` | thumbs up/down; report an unsupported answer |
| GET / PATCH | `/v1/admin/feedback` | review queue (admin) |
| POST / GET / DELETE | `/v1/admin/api-keys` | API keys (admin) |
| GET / POST | `/v1/auth/options`, `/v1/auth/register`, `/v1/auth/login` | sign-in options, sign-up (when `ALLOW_SIGNUP`), sign-in (open) |
| POST / GET / DELETE | `/v1/auth/logout`, `/v1/auth/password`, `/v1/auth/api-keys` | sign out, change password, the caller's own keys |
| POST / GET / PATCH / DELETE | `/v1/workspaces`, `/v1/workspaces/{id}`, `/v1/workspaces/{id}/members` | workspaces and their members with roles |
| POST / GET / PATCH / DELETE | `/v1/admin/users`, `/v1/admin/users/{id}` | people: add, role, disable, reset password, erase (admin) |
| GET / POST | `/v1/admin/audit`, `/v1/admin/retention`, `/v1/admin/retention/purge` | audit log and retention (admin) |
| GET | `/health`, `/ready` | liveness, readiness (open) |
| GET / POST | `/v1/traces`, `/v1/llm/health`, `/v1/llm/usage`, `/v1/retrieval/debug` | diagnostics: admin and `ENABLE_DEBUG_ROUTES` (off in prod) |

With `AUTH_ENABLED` (forced on in prod), every `/v1` call needs `Authorization: Bearer <token>`: a session token from `POST /v1/auth/login` or an access key. The bootstrap admin key is `ADMIN_API_KEY`. Unversioned paths (`/answers`, `/documents`, …) still work as deprecated aliases.

### Testing and product evaluation (Stage 14)

- `python -m pytest` runs the unit, integration and end-to-end suites (852 tests; CI enforces 93% coverage of `app/`). `tests/test_e2e_scenarios.py` walks the roadmap's eleven user scenarios through `/v1`.
- `python scripts/e2e_smoke.py` drives the Gloss app in Chromium against an isolated API (also a CI job).
- **Document versions:** upload with `replaces=<document id>`; the old version answers until the new one is ready, then it is removed.
- `python eval/product/product_eval.py --provider groq --model openai/gpt-oss-120b` measures answer quality on a separate corpus. Latest: 27/40 correct, 1 unsafe, every no-evidence question abstained. Details and known weaknesses in [docs/EVALUATION.md](docs/EVALUATION.md).

### Performance and cost (Stage 15)

- **Ingestion:** a 200-page PDF takes about 4 s on a 12-thread CPU without a GPU; embedding is 93% of that. Unchanged chunks keep their vectors, so re-ingesting or uploading a new version is about 5× faster.
- **Questions:** the system's own work is ~17 ms p50 per question; the model's time (p50 ~7 s with Groq gpt-oss-120b) dominates.
- **Cost:** about 760 input and 110 output tokens per question. `QUESTION_MAX_INPUT_TOKENS` / `QUESTION_MAX_OUTPUT_TOKENS` cap each question; set `LLM_PRICE_INPUT_PER_MTOK` / `LLM_PRICE_OUTPUT_PER_MTOK` and each answer reports `usage.cost_usd`.
- **Load:** one server process answers ~11 questions/s at 32 concurrent users (model simulated at 1.5 s per call), with no errors up to 64; it recovers queued uploads after a hard kill.
- Scripts: `scripts/perf_ingest.py`, `scripts/perf_query.py`, `scripts/load_test.py`. Details in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### Deployment and operations (Stage 16)

- **Containers:** `docker compose up -d --build` runs the API (unprivileged, embedding model in the image, no user data baked in) and Gloss behind nginx with security headers. Data lives in the `app-data` volume, backups in `app-backups`. `deploy/compose.https.yml` adds automatic HTTPS with Caddy.
- **Monitoring:** `GET /v1/admin/metrics` (JSON or Prometheus) covers requests, latency, model errors and tokens, ingestion jobs, storage, disk and backup age. `scripts/monitor.py` turns those into alerts (exit code and webhook).
- **Backups:** daily by default (`BACKUP_INTERVAL_HOURS`, `BACKUP_KEEP`), or on demand with `POST /v1/admin/backups`, consistent while the server runs.
- **Releases:** `scripts/stack_test.py` deploys a staging stack and checks smoke, restart, crash, rebuild, backup, restore, monitoring and a provider outage (CI job `stack`). `scripts/deploy_check.py` checks any deployment through its public URL. Older code refuses a database from a newer release, so a rollback restores the pre-upgrade backup.
- Guides: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/OPERATIONS.md](docs/OPERATIONS.md).

### Accounts, workspaces and security (Stage 13)

- **People and sign-in.** An admin adds people (`POST /v1/admin/users`), or anyone signs up when `ALLOW_SIGNUP=true`. Passwords are hashed with scrypt. Sign-in returns a session token (`hrs_…`, only its SHA-256 is stored). Repeated failures lock the account for `LOGIN_LOCKOUT_MIN` minutes. Each person can create access keys (`hrr_…`) that act as them, never with more rights than they have.
- **Workspaces.** Every knowledge base belongs to a workspace. Each person has a personal workspace; shared workspaces have members with the role viewer (read and ask), editor (upload and change) or owner (delete and manage members). Keys from before Stage 13 keep working in the shared workspace.
- **Isolation.** Every route that names a knowledge base, document, job, conversation or message checks the caller's workspace role. Outside the workspace the answer is 404, the same as for an id that does not exist; too low a role is 403. Conversations stay private to the person who asked. Admins are operators and reach everything.
- **Untrusted text.** Retrieved passages are neutralised before they reach the model, and an answer that only repeats the prompt is refused (`reason: prompt_echo`). The model cannot change who sees what: access is decided before retrieval.
- **What is recorded.** The audit log keeps sign-ins, account, key, workspace and deletion events, and every refused request, with ids and outcomes only. Logs carry no questions, answers or document text unless `LOG_CONTENT=true`.
- **Retention and erasure.** `RETENTION_DAYS` removes old conversations and traces, and `AUDIT_RETENTION_DAYS` old audit events, at startup or with `python scripts/purge.py`. `DELETE /v1/admin/users/{id}` erases a person with their keys, sessions, conversations, ratings and (with `delete_data=true`) their personal knowledge bases.
- **Backup and restore.**

  ```bash
  python scripts/backup.py create --out backups --label before-upgrade
  python scripts/backup.py verify  backups/backup-…-before-upgrade
  python scripts/backup.py restore backups/backup-…-before-upgrade --force   # with the server stopped
  ```

The isolation statement, what is logged, the deployment checklist and the known limits are in [docs/SECURITY.md](docs/SECURITY.md); the data model in [ADR-0006](docs/adr/0006-users-workspaces-migrations.md).

### Key settings (`.env`, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | `mock`, provider default | `groq` (`GROQ_API_KEY`), `ollama` or `mock` (not allowed in prod) |
| `LLM_FALLBACK_PROVIDER`, `LLM_FALLBACK_KEY_ENV` | empty | a second provider or account tried on rate limit, quota, timeout or outage |
| `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES`, `LLM_RATE_LIMIT_MAX_WAIT_S` | 60, 2, 90 | per-call limits |
| `RLM_MAX_STEPS`, `RLM_MAX_RETRIEVALS` | 3, 3 | loop bounds (at most 10) |
| `VERIFIER_ENABLED`, `RELATION_VERIFY` | true, true | answer checks; relation verification inside them |
| `TRACE_STORE`, `TRACE_MAX_ROWS` | true, 5000 | answer traces |
| `AUTH_ENABLED`, `ADMIN_API_KEY` | off in dev/test, on in prod; empty | API keys on `/v1`; the bootstrap admin key |
| `RATE_LIMIT_PER_MIN`, `RATE_LIMIT_MODEL_PER_MIN` | 600, 30 | per-caller limits (0 = off) |
| `ENABLE_DEBUG_ROUTES` | on in dev/test, off in prod | developer endpoints |
| `ALLOW_SIGNUP` | false | let anyone create an account |
| `SESSION_TTL_HOURS` | 168 | how long a sign-in lasts |
| `LOGIN_MAX_FAILURES`, `LOGIN_LOCKOUT_MIN`, `RATE_LIMIT_LOGIN_PER_MIN` | 5, 15, 10 | lockout and sign-in rate limit |
| `LOG_CONTENT` | false | put question, answer and document text in logs |
| `RETENTION_DAYS`, `AUDIT_RETENTION_DAYS` | 0, 365 | how long conversations, traces and audit events are kept (0 = for good) |
| `QUESTION_MAX_INPUT_TOKENS`, `QUESTION_MAX_OUTPUT_TOKENS` | 24000, 4000 | token budget per question across all model calls |
| `LLM_PRICE_INPUT_PER_MTOK`, `LLM_PRICE_OUTPUT_PER_MTOK` | 0, 0 | prices for `usage.cost_usd` (0 = not reported) |
| `BACKUP_DIR`, `BACKUP_INTERVAL_HOURS`, `BACKUP_KEEP` | `backups/`, 0 (24 in the image), 14 | where backups go, how often the server takes one, how many are kept |

### Validation of the product path

| Gate | Result |
|---|---|
| Retrieval engine vs frozen research retrieval | Meridian 60/60 and Northvale 44/44 queries return identical evidence |
| Product loop replaying the Phase 2 D episodes | 60/60 identical searches, evidence, model calls and answers |
| Product checks vs research checks | equal on 192 recorded rows plus R7/R8 live rows; wrong-relation (R2′b) items still blocked |
| **Live: product loop + checks with Groq on Meridian 60** | **60/60 correct** (Phase 2 D: 60/60); p50 6.3 s per question, ~1.1k tokens per question |

Details: [docs/REASONING.md](docs/REASONING.md#6-regression-gates).

---

## 🔬 Hybrid Retrieval Pipeline 2.0

Standard vector search retrieves text fragments with similar vocabulary or semantic embeddings, but struggles with multi-hop relations, structural hierarchies, and domain causality. Pure graph search excels at following structural links, but requires an exact entry point.

**Hybrid Retrieval Pipeline 2.0 combines both**:
1. **Vector Retrieval**: Seeds the search by finding top-$K$ semantically similar nodes via cosine similarity.
2. **Multi-Source Graph Expansion**: Executes a breadth-first search (BFS) up to `max_depth` (default: 2) from all vector seeds, capturing structural context and relational neighbors.
3. **Score Normalization & Fusion**: Fuses scores using a mathematically sound split formula.

### Mathematical Scoring Formulation

For nodes retrieved via vector search:
$$\text{Score}_{\text{unclamped}} = (\alpha \cdot \hat{s}_v) + (\beta \cdot g) - \left(\gamma \cdot \frac{\text{hop}}{\text{max\_depth}}\right)$$

For graph-only nodes discovered during expansion (no fake vector scores):
$$\text{Score}_{\text{unclamped}} = (\beta \cdot g) - \left(\gamma \cdot \frac{\text{hop}}{\text{max\_depth}}\right)$$

The final ranking score is clamped:
$$\text{Final Score} = \max(0.0, \text{Score}_{\text{unclamped}})$$

Where:
- $\alpha$ (`vector_weight`): Relative importance of semantic similarity (default: `0.6`).
- $\beta$ (`graph_weight`): Relative importance of graph relational structure (default: `0.4`).
- $\gamma$ (`path_distance_penalty`): Linear distance penalty per graph hop (default: `0.1`).
- $\hat{s}_v$: Min-max normalized cosine similarity within the vector result set:
  $$\hat{s}_v = \frac{s_v - v_{\min}}{(v_{\max} - v_{\min}) + \epsilon}$$
- $g$: Graph proximity score based on hop distance:
  $$g = \frac{1}{\text{hop} + 1}$$

### Full Explainability & Decomposition

Each result item returns a structured breakdown:

```json
{
  "node_id": "doc1",
  "raw_vector_score": 0.8421,
  "normalized_vector_score": 1.0,
  "graph_score": 1.0,
  "vector_contribution": 0.6,
  "graph_contribution": 0.4,
  "penalty_contribution": 0.0,
  "unclamped_final_score": 1.0,
  "final_score": 1.0,
  "retrieval_sources": ["vector", "graph"],
  "reason": {
    "rank": 1,
    "vector_rank": 1,
    "graph_rank": 1,
    "hop": 0,
    "edge": null,
    "retrieval_method": ["vector", "graph"]
  },
  "text": "Redis caching strategies and architecture..."
}
```

---

## 🤖 RLM: Retrieve-and-Reason Loop Model

The **RLM (Retrieve-and-Reason Loop Model)** subsystem (`rlm/`) introduces a bounded reasoning cycle over a frozen retrieval configuration.

### The Multi-Hop Reasoning Loop

```mermaid
sequenceDiagram
    participant User as Client / UI
    participant Loop as RLM Loop (loop.py)
    participant Retriever as Frozen Hybrid Retriever
    participant LLM as LLM Provider (Gemini / Claude / Mock)

    User->>Loop: POST /rlm/ask (Question, Corpus, Budget)
    Loop->>Retriever: Step 1: Initial Hybrid Retrieval
    Retriever-->>Loop: Top Evidence Chunks
    
    loop Up to max_steps or until DECIDE emits STOP
        Loop->>LLM: DECIDE_TEMPLATE (Question + Evidence Gathered)
        alt Sufficient Evidence
            LLM-->>Loop: Stop decision
        else Needs More Evidence
            LLM-->>Loop: Next targeted search sub-query
            Loop->>Retriever: Step N: Targeted Hybrid Retrieval
            Retriever-->>Loop: Additional Context Chunks
        end
    end

    Loop->>LLM: ANSWER_TEMPLATE (Question + Accumulated Evidence)
    LLM-->>Loop: Final Grounded Answer
    Loop->>User: Structured Response (Answer + Audit Trail + Cost/Tokens)
```

1. **Iteration Bounds**: Every iteration costs retrieval and generation. Iterations (`max_steps`, default 3) and retrieval operations (`max_retrievals`, default 3) are strictly bounded.
2. **Auditability**: All prompt templates are hashed with SHA-256 into the run record. Any template modification is instantly visible in benchmark records.
3. **Frozen Retriever Binding**: The loop reads `experiment_frozen_retrieval_config.json`. If this configuration is missing, the loop refuses to execute, preventing silent unverified retrieval.

### Provider Support & Privacy Guardrails

- **Mock Provider (`mock`)**: Completely offline and deterministic. Ideal for CI/CD, unit testing, and accounting validation without API credentials.
- **Google Provider (`google`)**: Powered by Google GenAI (`gemini-2.5-flash`, `gemini-1.5-pro`).
- **Anthropic Provider (`anthropic`)**: Powered by Anthropic Claude SDK (`claude-3-5-sonnet`, `claude-3-haiku`).
- **Privacy Enforcement**: Corporate/personal corpora (`production-uploads-v1`) are blocked by code guardrails from being dispatched to hosted third-party LLM providers.

### Deterministic Evaluation

The RLM evaluation engine (`rlm/evaluate.py`) tests accuracy without relying on stochastic LLM-as-a-judge:
- **Answer Correctness**: Evaluated against ground-truth regex patterns (e.g., procedure codes `MP-\d{3}`, policy codes `PL-[A-L]`, equipment codes `[A-Z]{2}-\d{1,3}`).
- **Evidence Coverage**: Computes whether the exact ground-truth answer-bearing chunks reached the context window.
- **Resource Metrics**: Tracks wall-clock latency (retrieval vs generation), token consumption (input/output), and step counts.

Measured results, including the token-optimization experiments (merged decide/answer calls, lean grounding, reasoning effort) and their provenance, are recorded in [RLM_EXPERIMENTS.md](RLM_EXPERIMENTS.md).

Phase 3 (robustness experiments R1–R6) is closed and tagged `phase3-final`. The final architecture comparison and the answers to the research questions are in the "Phase 3 close" section of [RLM_EXPERIMENTS.md](RLM_EXPERIMENTS.md). [REPRODUCE.md](REPRODUCE.md) explains how to verify every result hash and replay every experiment offline.

---

## 📊 Benchmarking & Fusion Ablation

The repository includes a rigorous benchmarking harness adhering to strict scientific validity:
- **Corpus Fingerprinting**: Datasets are bound to corpus SHA-256 digests. If node IDs collide or corpus text changes, benchmarks halt.
- **Propagating Errors**: Retrieval exceptions are never swallowed; failures produce invalid runs rather than misleading zero scores.

### Fusion Ablation Variants

Evaluated on the synthetic multi-hop dataset (`meridian-transit-v1` with 60 labeled queries across single-hop factual, 1-hop cause, and 2-hop causal queries):

| Variant | NDCG@5 | Recall@5 | Precision@5 | MRR | Latency (ms) | Description |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Control** | 0.3540 | 0.3750 | 0.0767 | 0.3478 | 11.00 ms | Unmodified Pipeline 2.0 with seed graph credit |
| **`no_hop0_graph` (Frozen)** | **0.4724** | **0.6333** | **0.1400** | **0.4169** | **11.66 ms** | **Hop-0 vector seeds receive no graph credit** |
| **`max_norm`** | 0.3540 | 0.3750 | 0.0767 | 0.3478 | 11.20 ms | Normalizes vector scores via $s / s_{\max}$ |
| **`rrf`** | 0.3120 | 0.3300 | 0.0650 | 0.3010 | 12.10 ms | Reciprocal Rank Fusion ($k=60$) |

### Selection Rule Outcome

The variant `no_hop0_graph` beat the control by **+0.1184 NDCG@5** (well above the 0.05 margin threshold) while preserving 1.0 NDCG on single-hop queries. It was selected and frozen in `experiment_frozen_retrieval_config.json`.

---

## 💻 Gloss: the Web App

The frontend (`Frontend/`, Vite, React 18 and Tailwind) is **Gloss**, a client of the `/v1` API. Ask a question about your documents and the answer comes back marked:

- **Solid green underline:** a cited passage states the sentence. The number after it opens that passage, with the sentences that back the claim highlighted.
- **Wavy ochre underline:** no passage states the sentence.
- **Margin notes:** each note sits beside its sentence and names its source, or says that none states it.
- **Status stamps:** *Not answered*, *Sources disagree*, *Corrected* or *Needs a clearer question*, each with the reason.

Answers stream. A progress trail shows each search and check while it runs, and "How this was answered" summarises them afterwards.

| Page | Route | What it does |
| :--- | :--- | :--- |
| Overview | `/` | Ask right away; recent questions, knowledge bases, server health |
| Knowledge bases | `/library` | Create, open, rename, delete |
| Documents | `/kb/:id` | Drag-and-drop upload with progress, live reading status, passages and stated links, retry, re-read, remove, answer settings |
| Ask | `/kb/:id/ask` | Conversations, streamed answers, follow-ups, limiting the answer to chosen documents, copy with sources, ratings, reports |
| Map | `/kb/:id/map` | Named things and links, with the sentence behind each link |
| Search passages | `/kb/:id/search` | Retrieval results and score breakdown, without the model |
| History | `/history` | Every question asked, by knowledge base and outcome |
| Workspaces | `/workspaces`, `/workspaces/:id` | Shared workspaces, members and roles; add, remove, leave, rename, delete |
| Account | `/account` | Profile, password change, your own access keys |
| People, Audit log | `/admin/users`, `/admin/audit` | Admin only: add people, set roles, disable, reset passwords, erase; the audit log with filters, retention and purge |
| Review queue, Access keys, Traces and model | `/admin/*` | Admin only: reports, API keys, answer traces and model usage |
| Research lab | `/lab/*` | Admin only: the Phase 1–3 research pages (nodes, edges, search, PDF, graph, RLM) |

With `AUTH_ENABLED=true`, Gloss opens on a sign-in page: email and password, sign-up when the server allows it, or an access key. It shapes its menu from `GET /v1/me`, so members never see admin pages, and viewers see no upload, rename or delete controls. Design, error handling and code layout: [Frontend/README.md](Frontend/README.md).

--- | :--- | :--- |
| **Dashboard** | `/` | Real-time counts of graph nodes, edges, vector documents, and quick links. |
| **Nodes** | `/nodes` | Table of all nodes with create, view, edit, and delete actions with JSON metadata validation. |
| **Edges** | `/edges` | Relationship manager supporting custom edge types, source/target IDs, and weight sliders. |
| **Search** | `/search` | Vector and Hybrid search with interactive sliders for $\alpha$, $\beta$, and $\gamma$, complete with score decomposition cards. |
| **PDF Upload** | `/pdf` | Drag-and-drop document upload with automatic text extraction, chunking, sequential graph linking, and immediate query execution. |
| **Graph View** | `/graph` | Interactive 2D graph canvas (`vis-network`) with drag, zoom, pan, node detail inspector, and edge weight thickness. |
| **RLM Studio** | `/rlm` | Interactive reasoning laboratory: run multi-step questions, inspect evidence chains, view dataset questions, and examine ablation metrics. |
| **Test Runner** | `/tests` | In-browser compliance test runner executing the 12 DevForge verification cases with instant visual status. |

---

## 🔌 Complete REST API Reference

The FastAPI backend exposes comprehensive CRUD, search, visualization, and reasoning endpoints.

### 1. Node Management

#### Create Node
```http
POST /nodes
Content-Type: application/json

{
  "id": "doc1",
  "text": "Redis caching strategies and memory optimization.",
  "metadata": { "category": "database", "priority": "high" },
  "embedding": null,
  "regen_embedding": true
}
```
**Response (200 OK):**
```json
{
  "status": "created",
  "id": "doc1",
  "embedding_dim": 384
}
```

#### Get Node
```http
GET /nodes/{id}
```
**Response (200 OK):**
```json
{
  "id": "doc1",
  "text": "Redis caching strategies and memory optimization.",
  "metadata": { "category": "database", "priority": "high" },
  "embedding": [0.023, -0.041, 0.015],
  "edges": [
    {
      "edge_id": "e_abc123",
      "target": "doc2",
      "type": "related_to",
      "weight": 0.85
    }
  ]
}
```

#### Update Node
```http
PUT /nodes/{id}
Content-Type: application/json

{
  "text": "Updated Redis caching guide with Redis Cluster details.",
  "metadata": { "category": "database", "version": 2 },
  "regen_embedding": true
}
```

#### Delete Node (Cascades Connected Edges)
```http
DELETE /nodes/{id}
```
**Response (200 OK):**
```json
{
  "status": "deleted",
  "id": "doc1",
  "removed_edges_count": 2
}
```

---

### 2. Edge Management

#### Create Edge
```http
POST /edges
Content-Type: application/json

{
  "source": "doc1",
  "target": "doc2",
  "type": "references",
  "weight": 0.85
}
```
**Response (200 OK):**
```json
{
  "status": "created",
  "edge_id": "edge_f1a2b3",
  "source": "doc1",
  "target": "doc2"
}
```

#### Get Edge
```http
GET /edges/{edge_id}
```

#### Update Edge Weight
```http
PUT /edges/{edge_id}
Content-Type: application/json

{
  "weight": 0.95
}
```

#### Delete Edge
```http
DELETE /edges/{edge_id}
```

---

### 3. Search & Retrieval

#### Vector Search
```http
POST /search/vector
Content-Type: application/json

{
  "query_text": "redis memory optimization",
  "top_k": 5,
  "metadata_filter": { "category": "database" }
}
```

#### Graph Traversal
```http
GET /search/graph?start_id=doc1&depth=2&type_filter=references
```

#### Hybrid Search (Pipeline 2.0)
```http
POST /search/hybrid
Content-Type: application/json

{
  "query_text": "how to optimize redis memory",
  "vector_weight": 0.6,
  "graph_weight": 0.4,
  "top_k": 5,
  "max_depth": 2,
  "path_distance_penalty": 0.1
}
```
**Response (200 OK):**
```json
{
  "query_text": "how to optimize redis memory",
  "vector_weight": 0.6,
  "graph_weight": 0.4,
  "pipeline_version": "2.0",
  "results": [
    {
      "node_id": "doc1",
      "raw_vector_score": 0.8842,
      "normalized_vector_score": 1.0,
      "graph_score": 1.0,
      "vector_contribution": 0.6,
      "graph_contribution": 0.4,
      "penalty_contribution": 0.0,
      "unclamped_final_score": 1.0,
      "final_score": 1.0,
      "retrieval_sources": ["vector", "graph"],
      "reason": {
        "rank": 1,
        "vector_rank": 1,
        "graph_rank": 1,
        "hop": 0,
        "edge": null,
        "retrieval_method": ["vector", "graph"]
      },
      "metadata": { "category": "database" },
      "text": "Redis caching strategies and memory optimization."
    }
  ]
}
```

---

### 4. PDF Ingestion & Graph Endpoints

#### Process PDF and Search
```http
POST /pdf/search
Content-Type: multipart/form-data

file: <binary_pdf_data>
query: "What are the failover procedures?"
```

#### Graph Structure & Statistics
- `GET /graph`: Returns full graph payload (`nodes`, `edges`, `stats`) for `vis-network` visualization.
- `GET /stats`: Returns total node counts, edge counts, and vector store document counts.

---

### 5. RLM (Retrieve-and-Reason) Endpoints

#### Ask RLM
```http
POST /rlm/ask
Content-Type: application/json

{
  "question": "Which maintenance procedure resolves transmission fault TX-440?",
  "provider": "mock",
  "model": null,
  "corpus_id": "meridian-transit-v1",
  "top_k": 5,
  "max_steps": 3,
  "max_retrievals": 3,
  "temperature": 0.0,
  "max_tokens": 512
}
```
**Response (200 OK):**
```json
{
  "question": "Which maintenance procedure resolves transmission fault TX-440?",
  "provider": "mock",
  "model": "mock-deterministic",
  "answer": "Procedure MP-104 resolves TX-440 transmission errors.",
  "evaluative": true,
  "iterations": 2,
  "retrieval_count": 2,
  "evidence": [
    {
      "node_id": "chunk_tx_440",
      "text": "Equipment TX-440 is serviced according to Procedure MP-104.",
      "hop": 0,
      "retrieved_by_vector": true
    }
  ],
  "latency": {
    "total_ms": 14.2,
    "retrieval_ms": 11.5,
    "generation_ms": 2.7
  },
  "answer_evaluation": {
    "gold_answer": "MP-104",
    "exact_match": true,
    "precision": 1.0,
    "recall": 1.0
  }
}
```

#### RLM Status, Datasets & Ablation Results
- `GET /rlm/status`: Checks active providers, API key availability, and frozen configurations.
- `GET /rlm/dataset?corpus_id=meridian-transit-v1`: Fetches benchmark questions and ground-truth answers.
- `GET /rlm/experiments`: Lists recorded experiment run artifacts.
- `GET /rlm/ablation`: Fetches recorded fusion ablation numbers across all variants.

---

## 🚀 Quick Start & Installation

### Prerequisites

- **Python**: Version 3.10, 3.11, or 3.12
- **Poetry**: Python dependency and packaging manager
- **Node.js**: Version 18+ and npm
- **Docker & Docker Compose** (Optional, for containerized run)

### Environment Setup

Create your `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` to supply optional LLM API keys:
```env
GOOGLE_API_KEY=your_google_gemini_key_here
ANTHROPIC_API_KEY=your_anthropic_claude_key_here
GROQ_API_KEY=your_groq_key_here
VITE_API_URL=http://localhost:8000
```
*(Note: You can run vector search, hybrid retrieval, graph traversal, and RLM with the `mock` provider without any API keys).*

---

### Option A: Docker Compose (Recommended)

Run the production stack (API + Gloss behind nginx, data in named volumes, daily backups) with one command. Set `APP_ENV=prod`, `LLM_PROVIDER`, the provider key and `ADMIN_API_KEY` in `.env` first:

```bash
docker compose up -d --build
```

- **Gloss**: [http://localhost:3000](http://localhost:3000) (sign in with **Use an access key** and the admin key)
- **API**: through the same origin under `/api/` (e.g. `http://localhost:3000/api/ready`); the API port is not published
- HTTPS, sizing, monitoring, backups, releases and rollback: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md); incident steps: [docs/OPERATIONS.md](docs/OPERATIONS.md)

---

### Option B: Local Development

#### 1. Backend Setup

```bash
# Install Python dependencies via Poetry
poetry install

# Populate databases with initial synced sample data
poetry run python ingest_data.py

# Start the FastAPI server
poetry run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The backend is live at `http://localhost:8000`.

#### 2. Frontend Setup

In a new terminal window:

```bash
cd Frontend

# Install node dependencies
npm install

# Start Vite dev server
npm run dev
```

The UI is live at `http://localhost:3000`.

---

## 🧪 Running Benchmarks, Ablations & Tests

### 1. Backend Pytest Compliance Suite
Runs all endpoint assertions and database lifecycle tests:
```bash
poetry run pytest tests/test_api_compliance.py -v
```

### 2. Standalone DevForge Test Runner
Executes the original 12 compliance cases sequentially:
```bash
poetry run python -m scripts.legacy.devforge_test_case
```

### 3. Production Retrieval Benchmark
Evaluates the hybrid retrieval engine against ground truth with strict verification:
```bash
# Benchmark on default synthetic corpus
poetry run python benchmark.py

# Benchmark on Romeo & Juliet corpus
BENCHMARK_CORPUS_ID=romeo-and-juliet-summary-v1 poetry run python benchmark.py
```

### 4. Fusion Ablation Experiment
Scores all 4 fusion mechanisms across query categories:
```bash
poetry run python experiments/fusion_ablation.py
```

### 5. Freeze Retrieval Configuration
Applies the formal programmatic selection rules to lock the champion retriever:
```bash
poetry run python experiments/freeze_retrieval_config.py
```

### 6. End-to-End RLM Evaluation
Runs the Retrieve-and-Reason loop across the benchmark dataset:
```bash
# Run with fast deterministic mock provider (5 queries)
poetry run python -m rlm.evaluate --provider mock --limit 5

# Run full evaluation with Google Gemini
poetry run python -m rlm.evaluate --provider google --model gemini-2.5-flash
```

### 7. Full Test Suite (research + product)
```bash
poetry run pytest -q          # all tests, including the product regression gates below
poetry run ruff check . && poetry run ruff format --check .
```

### 8. Product Regression Gates (Stages 9-10)
```bash
poetry run pytest tests/test_retrieval_regression.py    # Meridian 60 / Northvale 44: frozen evidence
poetry run pytest tests/test_reasoning_regression.py    # Phase 2 D episodes replayed through the product loop
poetry run pytest tests/test_checks_equivalence.py      # product checks == research checks (192 + live rows)
poetry run python scripts/product_regression.py --live  # product loop + checks with Groq on Meridian 60
poetry run python scripts/retrieval_latency.py          # retrieval latency on a real KB
```

---

## 📁 Project Directory Structure

```text
hybrid-rag-and-rlm/
├── app/                                 # FastAPI Backend Application
│   ├── main.py                          # FastAPI entry point, CORS, lifespan
│   ├── dependencies.py                  # Service singleton dependency provider
│   ├── models.py                        # Pydantic schemas (Pipeline 2.0 & RLM)
│   ├── service.py                       # Core HybridRetrievalService business logic
│   ├── vector_db.py                     # ChromaDB wrapper with LangChain
│   ├── config.py                        # Settings from .env, validated at startup
│   ├── observability.py                 # Request ids, JSON logs, error bodies
│   ├── storage/                         # SQLite metadata DB, migrations, repositories
│   ├── ingestion/                       # Parsers, chunking, embeddings, extraction, jobs
│   ├── retrieval/                       # Retrieval engine: frozen fusion, KB backends
│   ├── llm/providers.py                 # Groq / Ollama / mock, retries, fallback, usage
│   ├── reasoning/                       # Bounded loop, retrievers, answers, citations
│   │   └── checks/                      # Gate, relver-1.1, amb-1.0, cf-1.1, KB verdicts
│   └── routers/                         # API Endpoints
│       ├── nodes.py                     # Node CRUD (/nodes)
│       ├── edges.py                     # Edge CRUD (/edges)
│       ├── search.py                    # Vector, Graph, Hybrid Search (/search)
│       ├── pdf.py                       # PDF Ingestion & Search (/pdf)
│       ├── graph.py                     # Full graph visualization data (/graph)
│       ├── stats.py                     # System metrics (/stats)
│       ├── documents.py                 # Knowledge bases, documents, jobs
│       ├── retrieval.py                 # /retrieval/search, /debug, /config
│       ├── answers.py                   # /answers (loop + checks + citations)
│       ├── traces.py                    # /traces (developer-only)
│       ├── llm.py                       # /llm/health, /llm/usage (developer-only)
│       └── rlm.py                       # Reasoning loop & experiments (/rlm)
├── rlm/                                 # Retrieve-and-Reason Subsystem
│   ├── loop.py                          # Bounded retrieve-and-reason loop
│   ├── evaluate.py                      # Deterministic accuracy & coverage evaluator
│   ├── providers.py                     # LLM abstraction (Google, Anthropic, Mock)
│   └── verify_models.py                 # Live API key & model capability checker
├── experiments/                         # Research & Experimentation Harness
│   ├── fusion_ablation.py               # Fusion formula ablation experiments
│   └── freeze_retrieval_config.py       # Programmatic frozen config selection
├── graph_db/                            # NetworkX Graph Database Module
│   ├── graph_db.py                      # MultiDiGraph CRUD & BFS implementation
│   └── models.py                        # Graph data transfer objects
├── Frontend/                            # Modern React 18 + Vite Web Application
│   ├── src/
│   │   ├── pages/                       # UI Pages
│   │   │   ├── Dashboard.tsx            # System overview & stats
│   │   │   ├── Nodes.tsx                # Node management & JSON editor
│   │   │   ├── Edges.tsx                # Relationship management & weights
│   │   │   ├── Search.tsx               # Hybrid search with live weight sliders
│   │   │   ├── PDFUpload.tsx            # PDF drag-and-drop & instant indexing
│   │   │   ├── GraphView.tsx            # Interactive vis-network canvas
│   │   │   ├── RLM.tsx                  # Reasoning laboratory & ablation viewer
│   │   │   └── TestRunner.tsx           # In-browser compliance test suite
│   │   ├── components/Layout.tsx        # Navigation sidebar & header
│   │   ├── services/api.ts              # Axios client with complete TypeScript types
│   │   ├── App.tsx                      # Client-side routing
│   │   └── index.css                    # Tailwind CSS design system
│   ├── package.json
│   └── vite.config.ts
├── docs/                                # Architecture, ingestion, retrieval, reasoning, ADRs
├── tests/                               # Research and product test suites, regression gates
├── scripts/                             # Replay, latency, product regression
├── benchmark.py                         # Production retrieval benchmark harness
├── benchmark_dataset.json               # Ground truth labeled relevance dataset
├── scripts/legacy/devforge_test_case.py # Standalone API test runner
├── ingest_data.py                       # Unified Vector + Graph ingestion script
├── experiment_frozen_retrieval_config.json # Auditable champion configuration
├── Dockerfile.backend                   # Backend container definition
├── Dockerfile.frontend                  # Frontend multi-stage build (Nginx)
├── docker-compose.yml                   # Unified Docker Compose orchestrator
├── nginx.conf                           # Nginx reverse proxy configuration
├── pyproject.toml                       # Poetry dependencies & project metadata
└── README.md                            # Complete Project Documentation
```

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).
