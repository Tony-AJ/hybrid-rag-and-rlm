# Reasoning over knowledge bases (Stage 10)

`POST /answers` answers a question from one knowledge base. It runs:

1. the bounded SEARCH/ANSWER loop (`app/reasoning/loop.py`), a port of the research loop 1.7,
2. the answer checks (`app/reasoning/checks/`), the research checks R6–R8 validated,
3. deterministic citations (`app/reasoning/answers.py`): no model decides what is cited.

Every answer and every model failure is stored as a trace (`GET /traces/{id}`, developer-only).
The product code imports nothing from `rlm/` or `experiments/` (ADR-0001). The tests compare it with them.

```
question ─► KBRetriever (Stage 9 engine, frozen fusion, exact IDs)
              │
              ▼
          run_loop ── provider (Groq / Ollama / mock, fallback chain)
              │        limits: steps, retrievals, top-k, input and output tokens
              ▼
          run_checks: gate ─► relver-1.1 ─► amb-1.0 ─► cf-1.1   (VERIFIER_ENABLED, RELATION_VERIFY)
              │
              ▼
          cite: facts / uncertain / citations / documents
              │
              ▼
          response + trace (traces table, migration 3)
```

## 1. Providers (`app/llm/providers.py`)

| Concern | Behaviour |
|---|---|
| Providers | `groq` (OpenAI-compatible, `GROQ_API_KEY`), `ollama` (local, no key), `mock` (offline, not allowed in prod) |
| Health | `GET /llm/health` (developer-only) lists the provider's models: reachability, credential (401/403) and model availability; never raises |
| Timeouts | `LLM_TIMEOUT_S` per call; a timeout is retried `LLM_MAX_RETRIES` times, then `ProviderTimeout` |
| Transient errors | 5xx and connection errors are retried with backoff, then `TransientError` / `ProviderUnavailable` |
| Rate limits | 429 (per-minute limits): waits `Retry-After` (or backoff) up to `LLM_RATE_LIMIT_MAX_WAIT_S` in total, then `RateLimited` |
| Daily quota | 429 naming a daily limit: `QuotaExhausted` at once (waiting does not help) |
| Context window | 400/413/422 naming the context length: `ContextTooLong`, not retried |
| Malformed reply | no choices or no text: `MalformedResponse` |
| Fallback | `LLM_FALLBACK_PROVIDER` (and model, base URL, key variable for another account) is tried after any of the errors above except `ContextTooLong` |
| Usage | every call records provider, model, tokens, latency and attempts (`GET /llm/usage`, developer-only) |

## 2. The loop (`app/reasoning/loop.py`)

The ANSWER, DECIDE, STEP and GROUND templates are the research templates byte for byte (their SHA-256 hashes are asserted equal to `rlm.loop.TEMPLATE_HASHES`). The defaults are the Phase 2 D settings.

| Limit | Default | When reached |
|---|---|---|
| `max_steps` (`RLM_MAX_STEPS`, ≤ 10) | 3 | the model must answer from what it has |
| `max_retrievals` (`RLM_MAX_RETRIEVALS`, ≤ 10) | 3 | same |
| `top_k` per search | 5 | – |
| `max_evidence_chunks` | 12 | later chunks are not added |
| `max_input_tokens` | 24 000 | the loop stops; no answer yet means abstain `input_token_budget_exhausted` |
| `max_output_tokens` | 4 000 | same, `output_token_budget_exhausted` |
| grounding | lean | cited Links targets are fetched and the draft is checked against their text |

Other safe stops:

- a search repeated after normalisation is blocked (`repeated_search`);
- an empty `SEARCH:` falls back to the question, then is blocked as a repeat;
- an empty `ANSWER:` or empty output abstains `empty_model_output`; free text without a prefix is taken as the answer;
- `INSUFFICIENT EVIDENCE` abstains `model_abstained`, or `no_evidence` when nothing was retrieved;
- a cited target whose text cannot be fetched is recorded (`grounding_fetch.failed`) and not used as proof.

Graph links and source text stay distinct. Links lines (`<subject> <relation> -> <object>`) are what the graph says. The checks verify each one against source text before an answer that relies on it is kept.

## 3. The checks (`app/reasoning/checks/`)

| Order | Check | Over a knowledge base | Effect |
|---|---|---|---|
| 1 | gate (gate-1.0-schema) | entities from the KB registry | the answer names an entity no received evidence states: **abstain** |
| 2 | relver-1.1 (`RELATION_VERIFY`) | claim verdicts from stored relations (below) | contradicted claims are dropped if the rest is supported and complete (**corrected**), otherwise **abstain**; unverified path: **abstain** |
| 3 | amb-1.0 | KB relation graph | several text-supported answers: **ambiguous**, all listed |
| 4 | cf-1.1 | the received evidence | documents give different values: **conflict**, each value with its source |

Claim verdicts over a knowledge base (`kb.KBVerifier`), with relation key `relation:subject_type:object_type`:

- **supported**: a stored relation states it and its evidence sentence names both ends;
- **contradicted**: the KB states this relation of the subject for exactly one other object of that type, and never this one;
- **unverified**: an unverified extraction only, several other objects (not exhaustive), or nothing.

`co_mentioned` pairs and relations below `min_confidence` never count as relations. `VERIFIER_ENABLED=false` skips all checks. The answer is then returned as the model gave it, and the citations still mark unsupported sentences as uncertain.

## 4. Citations, facts and uncertainty (`app/reasoning/answers.py`)

For each sentence of the final answer:

1. **Keys:** the KB entities it names (whole words, case and dash insensitive) and the numbers it states.
2. **Cover:** greedily pick the evidence chunks that state the most uncovered keys, in evidence order on ties.
3. **Classify:** the sentence is a **fact** when the cited chunks state every key. Otherwise it is **uncertain**, with `why` naming what no chunk states. A sentence with no keys is a fact only when one chunk shares at least half of its content words.

Each citation carries the chunk, document id, file name, title, page, section and the best-matching sentence of the chunk as `quote`. `documents` groups citations per document. `multi_document` is true when more than one document is cited. If no sentence is a fact, a warning says so. Abstained answers carry no citations.

## 5. API

### `POST /answers`

```json
{
  "question": "Which procedure applies to the TX-440 traction inverter?",
  "kb_id": "kb_…",                  // omitted: the KB named "default"
  "document_ids": ["doc_…"],        // optional scope
  "verified_only": false,
  "min_confidence": 0.5,
  "top_k": 5,                       // 1–20
  "max_steps": 3, "max_retrievals": 3,   // optional, 1–10; default from settings
  "verify": true, "relation_verify": true // optional; default VERIFIER_ENABLED, RELATION_VERIFY
}
```

Response (abridged):

```json
{
  "answer_id": "…", "answer": "MP-101 applies to the TX-440 traction inverter.",
  "status": "answered", "abstained": false, "reason": null,
  "facts": [{"text": "MP-101 applies to the TX-440 traction inverter.", "citations": [1]}],
  "uncertain": [],
  "citations": [{"id": 1, "chunk_id": "…", "document_id": "…", "filename": "maint.md",
                 "page": null, "section": "Maintenance > Inverters",
                 "quote": "Maintenance procedure MP-101 applies to the TX-440 traction inverter."}],
  "documents": [{"document_id": "…", "filename": "maint.md", "citations": [1]}],
  "multi_document": false,
  "checks": {"gate": {…}, "relver": {…}, "ambiguity": {…}, "conflict": {…}},
  "loop": {"stop_reason": "model_stopped", "steps": 2, "draft": null},
  "usage": {"generation_calls": 2, "input_tokens": 1184, "output_tokens": 133, …},
  "model": {"provider": "groq", "model": "openai/gpt-oss-120b", …},
  "warnings": [], "versions": {…}, "trace_stored": true, "latency_ms": 1432.1
}
```

`status` is one of `answered`, `abstained`, `corrected`, `ambiguous`, `conflict`. When a check changed the answer, `loop.draft` holds the model's answer.

| Status | When |
|---|---|
| 404 | unknown `kb_id`, or no default KB |
| 409 | the KB was embedded with another model |
| 413 | question plus evidence exceed the model context (lower `top_k`) |
| 422 | invalid request (empty question, out-of-range limits) |
| 429 | rate limit (with `Retry-After` when known) or daily quota |
| 502 | the model returned an unusable response |
| 503 | the model is unreachable or failing, fallback included |
| 504 | the model timed out |

A KB, or a document scope, with no completed documents abstains at once without calling the model. `document_ids` that are not completed documents of the KB are reported in `warnings`.

### `GET /traces`, `GET /traces/{id}` (developer-only)

Enabled when `ENABLE_DEBUG_ROUTES` is on (default off in prod). The list is newest first, with filters `kb_id`, `status` (including `error`), `limit` ≤ 500 and `offset`. A trace holds:

- the request;
- every event with its time offset: request, generation (stage, tokens, provider, latency, fallbacks), search (query, retrieved ids, new evidence), search_blocked, fetch_failed, loop_done, evidence, checks (every decision and reason), citations, done or failed;
- the loop steps and the exact prompts;
- the evidence ids with their sources;
- the response.

`TRACE_STORE=false` stops storing traces, and `TRACE_MAX_ROWS` (default 5000, 0 = unlimited) prunes the oldest. A failure to store a trace is logged and never fails the answer.

Logs (`app.answers`) carry the answer id, events and decisions as structured fields. They never contain the question, prompts or model output, which stay in the trace store.

## 6. Regression gates

| Gate | How | Result |
|---|---|---|
| Templates | `tests/test_reasoning_regression.py` | hashes equal the research templates |
| Phase 2 D episodes, offline | the recorded model outputs replayed through the product loop and engine | **60/60 identical** (searches, evidence, calls, grounding, answers); 60/60 correct |
| Checks equivalence | `tests/test_checks_equivalence.py`: research vs product on the 192 R6 Part A rows, R7 and R8 live rows | equal field for field; R2′b wrong-relation items still blocked; pipeline final = research I+ on all 192 |
| KB checks | `tests/test_checks_kb.py`, `tests/test_answers.py`, `tests/test_traces.py` | every verdict, status, error mapping and trace path |
| **Live, Meridian 60** | `python scripts/product_regression.py --live` (Groq `openai/gpt-oss-120b`, Phase 2 D settings) | **60/60 correct** after checks (loop alone 59/60) |

### Live result (2026-12-05, `experiment_product_regression_live_groq.json`)

Groq `openai/gpt-oss-120b`, temperature 0, max_tokens 512, provider-default reasoning effort, limits 3/3/top-5, lean grounding; product loop over the product engine, then the product checks (schema v1.1); scored with `rlm.evaluate.score_answer`.

| Measure | Result |
|---|---|
| Final answers correct (after checks) | **60/60 (100%)**, equal to Phase 2 D; none lost |
| Loop answers correct (before checks) | 59/60 |
| Changed by the checks | 1 (item 31: the model named MP-102 only; amb-1.0 found MP-101 and MP-102 both supported and listed both, which is the gold set) |
| Check statuses | answered 59, ambiguous 1; 0 abstentions, 0 false rejections |
| By category (final) | single-hop 20/20, 1-hop cause 10/10, 2-hop incident-to-procedure 20/20, authorisation 6/6, adjacency 4/4 |
| Model calls | 84 (mean 1.4 per question), mean 1.05 searches |
| Tokens | 52 163 input, 13 350 output (about 1.1k per question) |
| Latency per question (loop + checks, including Groq queueing) | p50 6.3 s, p95 16.1 s |

Run-to-run model variation is real: on item 31 the live loop answer differed from the recorded D episode. The checks still produced the full, correct answer; they did not just pass the model's answer through.

## 7. Limitations

- **Citations are lexical.** A sentence counts as stated when its entities and numbers appear in the cited chunks. Paraphrased claims without entities or numbers fall back to word overlap. The relation itself is verified by relver, not by the citation step.
- **Units.** cf-1.1 detects conflicting values only with units of three or more letters ("kilowatts", not "kW"), as in the research.
- **Contradiction needs exhaustiveness.** relver marks a relation contradicted only when the KB states it for exactly one other object; with several, it stays unverified and the answer abstains.
- **A failed model call stores no prompts.** The trace keeps the events up to the failure, without the prompts of that call.
- **No streaming and no conversations yet** (Stage 11).
