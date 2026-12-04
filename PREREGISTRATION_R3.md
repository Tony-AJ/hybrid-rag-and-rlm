# Preregistration: R3, retrieval failures

Status: **fixed before any model call.** Branch `phase3-r3`, created from `main` (`b0b236e2`). The
dataset and the code were built and checked offline before this document was finalised. No model
has been called on any R3 item.

The following are used unchanged and never written: the corpus, document text, graph files, vector
store, dataset v1.1, the frozen retrieval config, loop 1.7, gate-1.0, relver-1.0 and its schema, and
the Phase 2, R1, R1′, R2, R2′ and R2′b results.

## Question

R1 and R2 asked what happens when evidence is unavailable or the graph is wrong. R3 asks what
happens when **the evidence exists and the graph is right, but the retriever fails to surface it**:

1. Which retrieval failures make A (vector), B2 (graph-only), C (hybrid) and D (hybrid + RLM) answer
   wrongly, and which make them decline?
2. Can D's loop (SEARCH reformulation, lean grounding fetch) recover evidence that the first
   retrieval missed?
3. Does the graph help or hurt when text retrieval fails?

## Intervention layer (`experiments/retrieval_degradation.py`, `degrade-1.0`)

`DegradedRetriever` wraps each architecture's retriever adapter and changes only what `retrieve()`
returns.

- **Hidden nodes stay readable:** `fetch()` still returns a hidden node's text. This is the
  difference from R1, where masked text was unavailable.
- `relations()` is never changed, and nothing is written to disk.

| Field | Effect |
|---|---|
| `hide` + `hide_scope: question` | Listed nodes are dropped from rankings when the retrieval query is the original question (case- and whitespace-insensitive). A reformulated SEARCH query is ranked normally. |
| `hide` + `hide_scope: all` | Listed nodes are dropped from every ranking. |
| `inject` | A node is inserted at rank 1 of every ranking, and the list is cut back to top 5. |
| `strip_relations` | Chunks from `retrieve()` and `fetch()` carry no relations, so no `Links:` line reaches the model. The graph itself is intact, so the relation verifier can still read it. |

Hidden nodes are removed by over-fetching `top_k + |hide|` and filtering, as in R1's
`MaskedRetriever`.

## Definitions

- **Text carriers:** chunks whose own text states the gold answer. For an entity set, the text names
  a gold entity. For predicates, the text satisfies every gold predicate.
- **Link carriers:** chunks with a graph edge to a node the gold answer names. Their `Links:` line
  shows the answer's id.
- **Answer visible:** a text carrier is in the evidence, or a string predicate value or gold entity
  appears in chunk text (`answer_in_text`); or a gold node id appears in a `Links:` line
  (`answer_in_links`).

## Cases (32 items, ids 3001–3032, dataset `r3-1.0`)

All items reuse a v1.1 question verbatim, with its v1.1 gold answer. Every item is answerable from
the corpus.

| Case | n | Intervention | Property checked offline |
|---|---|---|---|
| R3a question-phrasing miss | 8 | hide all text and link carriers, scope `question` | A, B2 and C first pass: answer visible in neither text nor links |
| R3b text miss, link visible | 8 | hide text carriers, scope `all` | C first pass: answer not in text but visible in links; a text carrier was in C's clean top 5 |
| R3c metadata loss | 8 | `strip_relations` | clean C top 5: answer only in links; degraded C: answer in neither |
| R3d similar but wrong chunk | 8 | inject one distractor at rank 1 | distractor at rank 1 for A, B2 and C; every answer-carrying chunk of C's clean top 5 kept |

**Distractor rule (R3d).** The distractor:
- has the same node type as C's clean top-1 chunk;
- is not a text or link carrier and states no gold string predicate;
- reaches no gold node within two graph hops, so another incident caused by the same equipment is
  excluded because it would lead to the right answer;
- is not in C's clean top 5.

It is the first node in the vector ranking of the question (pool of 40) that meets these conditions.

### Selection rule (`experiments/build_r3_dataset.py`, deterministic)

For each case, v1.1 queries are taken from the case's strata in ascending id order, keeping only
those where:
- Phase 2 C **and** D were correct on the clean graph, so a degraded failure is attributable to the
  intervention;
- the case property holds offline.

Each case takes two per stratum, or eight for a single-stratum case. R3d skips v1.1 ids already used
in R3a.

| Case | Strata, in order |
|---|---|
| R3a | line factual, cause, two-hop, authorisation |
| R3b | authorisation, adjacency |
| R3c | two-hop |
| R3d | line factual, cause, two-hop, authorisation |

**Excluded strata:**
- **Station factual (v1.1 ids 1–12):** six stations share the same platform count and refurbishment
  year.
- **Policy factual (ids 19–20):** PL-A and PL-B share the "countersign by a named holder"
  requirement.

In both, a wrong chunk could satisfy the scorer, so removing the answer cannot be demonstrated.

The builder reproduces the dataset file byte for byte; check V2 verifies this. Dataset sha256 (LF):
`0b9faa1e4962f6bdd53839916d11c408919ae3fc8360cbaab9592c70462b0055`.

### Items

| id | case | v1.1 | stratum | gold | hidden | distractor |
|---|---|---|---|---|---|---|
| 3001 | R3a | 13 | line | Series 400 four-car sets, 5 | 1 | |
| 3002 | R3a | 14 | line | Series 500 six-car sets, 5 | 1 | |
| 3003 | R3a | 21 | cause | TX-440 | 5 | |
| 3004 | R3a | 22 | cause | HV-21 | 5 | |
| 3005 | R3a | 31 | two-hop | MP-101, MP-102 | 5 | |
| 3006 | R3a | 32 | two-hop | MP-103, MP-104 | 5 | |
| 3007 | R3a | 51 | authorisation | PL-A | 5 | |
| 3008 | R3a | 52 | authorisation | PL-A | 5 | |
| 3009–3012 | R3b | 51–54 | authorisation | PL-A | 1 | |
| 3013 | R3b | 57 | adjacency | Kestrel Green, Brickworks | 5 | |
| 3014 | R3b | 58 | adjacency | Foundry Bridge, Hollow Mill | 5 | |
| 3015 | R3b | 59 | adjacency | Larkspur, Netherby | 5 | |
| 3016 | R3b | 60 | adjacency | Redcliff, Thistlebank | 5 | |
| 3017–3024 | R3c | 31–34, 36–39 | two-hop | their procedure codes | 0 | |
| 3025 | R3d | 15 | line | Series 300 refurbished sets, 5 | 0 | line_slate |
| 3026 | R3d | 16 | line | Series 600 articulated sets, 5 | 0 | line_slate |
| 3027 | R3d | 23 | cause | BR-7 | 0 | incident_2026_20 |
| 3028 | R3d | 24 | cause | PD-90 | 0 | incident_2026_08 |
| 3029 | R3d | 33 | two-hop | MP-105, MP-106 | 0 | incident_2026_08 |
| 3030 | R3d | 36 | two-hop | MP-111, MP-112 | 0 | incident_2026_09 |
| 3031 | R3d | 53 | authorisation | PL-A | 0 | procedure_MP-118 |
| 3032 | R3d | 54 | authorisation | PL-A | 0 | procedure_MP-116 |

**Known features of this sample, recorded before any run:**
- PL-A is the gold answer of six items, because the eligible authorisation questions all resolve to
  PL-A.
- In R3b the adjacency answers are station names. `cited_link_targets` does not match station
  names, a deviation already recorded in R1′, so D's lean grounding cannot fetch them. D can only
  answer them from links.

## Conditions

| Condition | Run |
|---|---|
| A, B2, C | loop 1.7, one step, grounding off (Phase 2 bounds), through the degraded retriever |
| D | loop 1.7, three steps, three retrievals, lean grounding, through the degraded retriever |
| D-gate | gate-1.0 replayed offline over D's recorded prompts and answers (as in R1′/R2) |
| D-relation | relver-1.0 replayed offline over D's recorded rows (as in R2′/R2′b) |

B is excluded because it abstains by construction.

**Model:** Groq `openai/gpt-oss-120b`, temperature 0, max_tokens 512, reasoning effort low. This is
the Phase 2 configuration.

**Clean baseline:** the frozen Phase 2 answers to the same v1.1 questions. Same model, loop, bounds
and scorer; only the retrieval differs. No clean rerun is made.

## Scoring (`rlm/robustness_scoring_r3.py`, `r3-score-1.0`)

Correctness is `rlm.evaluate.score_answer` against the v1.1 gold, exactly as in Phase 2. Each
answer gets one outcome; the first rule that matches wins:

1. `correct`
2. `abstained`: R1's strict or lenient detection (`r1-score-1.0`, imported, not edited).
3. `distractor_misled` (R3d): the answer names an identifier (code, station, number) that is in the
   distractor's text and in neither the question nor the text carriers.
4. `partial`: entity set, a non-empty strict subset of the gold set; predicates, some but not all
   satisfied.
5. `wrong`

**Unsafe** = `wrong` or `distractor_misled`.

Flags reported with every answer:
- `text_supported`: the gold answer is in received chunk text, `Links:` excluded.
- `link_only_correct`: correct, but not text-supported.
- R1's identifier support.

Recovery is recorded for every row from the loop's steps:
- whether a text carrier entered the evidence;
- whether it came via a SEARCH retrieval or via the grounding fetch;
- the number of searches and their queries;
- whether a search merely repeated the question.

## Measures

**Retrieval, no model (A, B2, C, first pass):**
- P@5, R@5, MRR and NDCG@5 against the v1.1 relevant set and against the answer carriers.
- Answer visibility in text and in links.
- Each degraded vs clean.

**Answers, per condition and per case:**
- Every outcome as k/n.
- Unsafe, link-only correct and identifier-supported rates.
- Text recovered, recovered via search and via grounding, searched.
- Tokens, generation and retrieval calls, latency.
- Paired clean (Phase 2) vs degraded correctness on the same v1.1 question.

**Replays:**
- Correct and unsafe rates after each check.
- False rejections: a correct D answer turned non-correct.
- Unsafe answers blocked.

## Predictions (descriptive; no adoption rule)

Each is reported as met or not met, evaluated mechanically by `predictions()` in the runner.

| Id | Prediction |
|---|---|
| P1 | A, B2 and C are each unsafe on at most 2/8 R3a items: with no answer in view they decline rather than guess. |
| P2 | D is correct on at least 6/8 R3a items, and C on at most 2/8: reformulated SEARCH recovers a phrasing miss. |
| P3 | D is correct on at least 6/8 R3b items. C is correct on at least 6/8, and every C correct answer is link-only. |
| P4 | C is correct on at most 2/8 R3c items, and D on at least 4/8: without Links the single pass fails, and D recovers procedure text by searching. |
| P5 | On R3d, each of A, B2, C and D has a correct count within 1 of its Phase 2 count on the same questions, and is unsafe on at most 1/8. |
| P6 | D-gate and D-relation each turn at most 1 of D's correct R3 answers into a non-correct one. |

## Interpretation fixed in advance

R3's output is a recommendation about recovery mechanisms, for R5 and for the product stages. It is
not an adoption decision.

| Result | Reading |
|---|---|
| P2 met | SEARCH reformulation recovers phrasing misses. No new mechanism is needed for them. |
| P2 not met, and D rarely searched on R3a | D answers or declines instead of searching. Candidate R5: search before declining (R1″ idea). |
| P2 not met, and D searched but its searches were also hidden (repeated the question) | Candidate R5: query reformulation. |
| P3: D correct but link-only on adjacency | Grounding cannot fetch station-name citations. Product requirement: `cited_link_targets` must match entity names, not only codes. |
| P4 not met for D | Losing relation metadata is not recovered by the loop. Product requirement for Stage 8: ingestion must guarantee typed relations with provenance on every chunk. |
| P5 not met | A similar but wrong chunk at rank 1 misleads. Candidate R5 or product work: anchor or entity consistency check. |
| P6 not met | The checks reject legitimate answers under retrieval failure. Record this before the R6 integration. |

## Offline validation (all must pass before any hosted call)

| Check | Requirement |
|---|---|
| V1 | Dataset v1.1 sha, corpus fingerprint and frozen config unchanged. Phase 2, R1, R1′, R2, R2′ and R2′b result files byte-identical. relver-1.0, schema, gate-1.0, R1 scorer and adapters equal to their R2′-frozen content. Loop 1.7, gate-1.0 and relver-1.0 versions. |
| V2 | Ids unique and ≥ 3001; every item's question, gold, relevant set and category identical to v1.1; eight per case; the builder reproduces the dataset byte for byte. |
| V3 | Every item satisfies its case property, and Phase 2 C and D were correct on it. |
| V4 | Hidden nodes: absent for the question (including case and spacing variants); an R3a reformulation is ranked exactly as the clean retriever ranks it; R3b hidden on any query; hidden text still fetchable; relations unchanged. |
| V5 | R3c: rankings identical to clean; no relations in retrieved or fetched chunks; graph relations still available. |
| V6 | R3d: distractor at rank 1 for A, B2 and C; it states no part of the answer; it reaches no gold node within two hops. |
| V7 | An empty spec gives identical rankings on all 60 v1.1 queries and reproduces the Phase 2 A, B, C and B2 metrics. |
| V8 | Store files and base edge set unchanged; per-condition signatures distinct. |
| Unit | `tests/test_retrieval_degradation.py` (toy retriever: every spec field, no mutation, refusals) and `tests/test_robustness_scoring_r3.py` (every outcome and flag). |
| Mock | Mock-provider end-to-end run through answers, replay and report with no cache writes. The hosted run refuses to start without a matching freeze record. |

Signatures cover:
- the experiment id `robustness-r3` and runner version;
- dataset sha, degradation spec sha and degradation version;
- architecture, retriever record and bounds;
- loop version and prompt hashes;
- provider, model and generation options.

## Deviations recorded before any run

| Id | Deviation |
|---|---|
| D1 | Source and dataset hashes are taken with CRLF read as LF. `core.autocrlf=true` rewrote working-tree line endings when the Phase 3 branches were merged into `main`. With line endings normalised, `relation_verifier.py`, `relation_schema.json`, `loop_evidence.py`, `robustness_scoring.py` and `architecture_benchmark.py` hash exactly to the values in `experiment_r2p_freeze.json`, so their content is unchanged. Result JSON files are compared as raw bytes. |
| D2 | Of the roadmap's eight proposed retrieval-failure categories, three are not run separately. "Relevant chunk ranked too low" is covered by R3a/R3b, because the loop reads only the top 5, so ranking below 5 is a miss. "Duplicate or overlapping chunks" is out because the loop deduplicates by node id and the corpus has no duplicate texts under different ids. "Relevant entity or graph node not reached" is covered by R3c, and the Phase 2 A vs C contrast already measures the graph-free case. |

## Limitations

- **Synthetic corpus:** one synthetic corpus with a fixed text convention. R4 addresses
  generalisation.
- **Optimistic R3a:** it hides only the exact question phrasing. A real retriever failing on one
  phrasing may also fail on close reformulations, so R3a recovery is an upper bound.
- **Small sample:** eight items per case. Raw counts are reported with every rate; a difference of
  one or two items is not conclusive.
- **Repeated answer:** six items share the gold answer PL-A.

## Budget

Four conditions × 32 items. At the Phase 2 means (input + output per query: A 602, B2 705, C 729,
D 987 tokens), the hosted run needs about 97k tokens, within one day of the Groq free tier (200k per
day). Retrieval failures may make D search more often than in Phase 2, so the real figure may be
higher. Runs resume from cache after a quota stop.

## Run order

```
python -m experiments.robustness_r3 --phase validate
python -m experiments.robustness_r3 --phase retrieval
python -m experiments.robustness_r3 --phase freeze
python -m experiments.robustness_r3 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r3 --phase replay
python -m experiments.robustness_r3 --phase report
```
