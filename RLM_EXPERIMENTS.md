# RLM Experiments: Token Optimization on `meridian-transit-v1`

Research log for the bounded retrieve-and-reason loop (`rlm/loop.py`), evaluated by
`rlm/evaluate.py`. Each change below was measured on its own, against the same
queries, before the next one was made. Every number comes from a saved result file
listed in [Result files](#result-files).

## Setup (shared by every run below)

| Item | Value |
|---|---|
| Corpus | `meridian-transit-v1`, 160 chunks, 412 typed edges, fingerprint `63cf21ec4c8c…` |
| Dataset | 60 queries, version 1.1, sha256 `8f61e760d6ec…` (20 single-hop factual, 10 cause, 6 authorisation, 4 adjacency, 20 two-hop incident-to-procedure) |
| Retrieval | Frozen config `experiment_frozen_retrieval_config.json` (sha256 `0e944282aa60…`): variant `no_hop0_graph`, α 0.6, β 0.4, γ 0.1, seed_k 5, max_depth 2, top_k 5 |
| Model | Groq `openai/gpt-oss-120b`, temperature 0.0, max_tokens 512, verified against the provider's model list |
| Scoring | Deterministic, no LLM judge. Scorer `rlm-score-1.3`, evaluator `rlm-eval-1.1` |
| Loop bounds | max_steps 3, max_retrievals 3, top_k 5, max_evidence_chunks 12, max_grounding_chunks 4 |

Metrics: **accuracy** is an exact match of the extracted identifiers (procedure,
policy and equipment codes, station names) or of all answer predicates.
**Evidence coverage** is the share of ground-truth chunks that were in the
evidence the model read. Token counts are the provider's reported usage, summed
over all generation calls of a query.

## Headline result (all 60 queries)

| Configuration | Accuracy | Coverage | Input/query | Output/query | Gen. calls | Gen. latency |
|---|---|---|---|---|---|---|
| Loop 1.2: separate decide and answer calls, full grounding | 100% | 1.000 | 1,721 | 316 | 2.38 | 13.2 s |
| **Loop 1.7: merged calls, compact links, lean grounding** | **100%** | **1.000** | **869** (−50%) | **218** (−31%) | **1.4** | **6.0 s** |
| Loop 1.7 + `reasoning_effort: low` | **100%** | **1.000** | 870 | **103** (−67%) | 1.4 | 6.3 s |
| Loop 1.7, grounding off (diagnostic only) | 100% | 0.658 | 712 | 146 | 1.1 | 5.8 s |

Targets set at the start: input under 1,300 and output under 200 tokens per query,
with accuracy held at 100%. Lean grounding plus low reasoning effort meets all
three on the full set.

### By category (all 60 queries)

| Category | n | Lean: in / out | Lean + low effort: in / out | Grounding off: coverage |
|---|---|---|---|---|
| single-hop factual | 20 | 653 / 180 | 653 / 62 | 1.00 |
| 1-hop cause | 10 | 704 / 123 | 705 / 73 | 0.90 |
| 1-hop authorisation | 6 | 758 / 147 | 757 / 86 | 0.83 |
| 1-hop adjacency | 4 | 650 / 123 | 650 / 65 | 1.00 |
| 2-hop incident to procedure | 20 | 1,244 / 342 | 1,246 / 171 | 0.07 |

Accuracy was 100% in every category for all three loop 1.7 runs.

## What each change did (20 two-hop queries)

Two-hop questions ("Which maintenance procedures cover the fault that stopped
service at X?") cost the most and broke most often, so each step was gated on them.

| Run | Change from the previous row | Accuracy | Input | Output | Calls |
|---|---|---|---|---|---|
| Separate calls | (baseline for this table) | 100% | 2,253 | 419 | 3.0 |
| Merged, compact links | One call either answers or asks to search | 100% | 1,667 | 310 | 2.1 |
| Merged, full links | Same, with every edge listed | 100% | 1,691 | 310 | 2.0 |
| One step only | No follow-up search possible | **85%** | 1,376 | 263 | 1.9 |
| Merged, compact, lean grounding | Grounding re-checks against cited chunks only | 100% | 1,263 | 355 | 2.1 |

Findings:

1. **Re-sending evidence costs more than evidence size.** Each generation call
   carried the whole evidence block. Merging the decide and answer calls removed one
   call on most queries and cut input by 26%.
2. **Compact links barely matter.** Showing each connected pair of nodes once,
   instead of every edge and its inverse, saved 24 input tokens per query (1.4%).
   An earlier version that hid every link between chunks already in evidence
   dropped two-hop accuracy to 85%. It hid `equipment maintained_by MP-x, MP-y`,
   which is the one fact saying both procedures apply.
3. **Follow-up search is necessary.** Limiting the loop to one retrieval lost 3
   of 20 two-hop answers.
4. **The grounding call was the remaining duplication.** It fired on 19 of 20
   two-hop queries and re-sent the full evidence (about 815 tokens) to add one or
   two chunks. Lean grounding sends only the chunks whose links cited the new nodes
   plus the fetched chunks (about 456 tokens). The re-checked answer kept the same
   procedure codes in all 19 cases; only wording changed.
5. **Reasoning effort drives output tokens.** Most output tokens were gpt-oss
   reasoning, not answer text. `reasoning_effort: low` halved output again with no
   accuracy loss.

## What grounding contributes

With grounding off, accuracy stays at 100% but evidence coverage falls from 1.000 to
0.658, and to 0.07 on two-hop questions. The model answers from graph edges listed
in the evidence (`Links: maintained_by -> procedure_MP-101, procedure_MP-102`)
without reading the procedures themselves. Grounding is what makes the answer rest
on retrieved text rather than on edge labels alone. That is why grounding-off is
kept as a diagnostic and not as a candidate configuration.

## Scorer fixes made along the way

Several early "wrong" answers were correct answers the scorer could not read. They
were fixed before the experiments above, and every result file was re-scored with
the same scorer (`rlm-score-1.3`):

- Typographic dashes and spaces (`PL‑A` with U+2011, `Series 400` with U+202F)
  are folded to ASCII before matching.
- Chunk ids count as their entity: `procedure_MP-107` is MP-107,
  `station_kestrel_green` is Kestrel Green.
- An entity the question itself names ("either side of Alder Vale") is not counted
  as a wrong pick.

## Reproducing

```powershell
# Loop 1.7, lean grounding (headline configuration)
python -m rlm.evaluate --provider groq --model openai/gpt-oss-120b --corpus meridian-transit-v1 --grounding lean --resume
# + low reasoning effort
python -m rlm.evaluate --provider groq --model openai/gpt-oss-120b --corpus meridian-transit-v1 --grounding lean --reasoning-effort low --resume
# grounding off (diagnostic)
python -m rlm.evaluate --provider groq --model openai/gpt-oss-120b --corpus meridian-transit-v1 --grounding off --resume
# Two-hop comparisons: add --category 2-hop --no-cache-write, and --separate-decide, --full-links or --max-steps 1
```

`--resume` reuses per-query results stored in a cache file named by the run's
configuration signature, so a run stopped by the provider's daily quota continues
where it stopped. The signature covers corpus, dataset, retriever, provider, model,
prompt template hashes, loop version and bounds, evaluator version, and
`reasoning_effort` when set.

## Result files

| File | Run | Signature | Recorded (UTC) |
|---|---|---|---|
| `experiment_rlm_eval_meridian-transit-v1_groq_loop12_full60.json` | Loop 1.2, 60 queries | n/a (pre-signature cache) | 2026-11-02 04:06 |
| `experiment_rlm_eval_meridian-transit-v1_groq_lean_full60.json` | Loop 1.7 lean, 60 queries | `9d198654f6d2` | 2026-11-02 06:56 |
| `experiment_rlm_eval_meridian-transit-v1_groq_lean_low_full60.json` | Loop 1.7 lean + low effort | `0c7795b8eaf8` | 2026-11-02 07:10 |
| `experiment_rlm_eval_meridian-transit-v1_groq_off_full60.json` | Loop 1.7 grounding off | `c1809adbc506` | 2026-11-02 07:16 |
| `exp_baseline_2hop.json`, `exp_C_2hop.json`, `exp_Bfull_2hop.json`, `exp_A_2hop.json`, `exp_C_lean_2hop.json` | Two-hop comparisons above | n/a (`--no-cache-write`) | 2026-11-02 |

Each file carries a `reproducibility` block: git revision, corpus fingerprint,
dataset hash, frozen retrieval config hash, generation settings, prompt template
hashes, loop version and bounds.

## Limitations

- **One synthetic corpus, 60 queries, one model.** These results show the loop's
  behaviour on `meridian-transit-v1` with gpt-oss-120b. They are not evidence of
  general performance on other corpora or models.
- **Single runs.** Each configuration ran once at temperature 0. Hosted inference
  is not guaranteed to be deterministic, and latency in particular varied with
  provider load and per-minute rate-limit waits.
- **Partly cached rows.** In the loop 1.2 run, 20 of 60 rows came from an
  earlier same-configuration run; in the lean run, 16 of 60 did. Cached rows were
  produced under the identical signature.
- **Signature gap.** The run signature does not yet include `temperature` or
  `max_tokens`. Changing either with `--resume` would wrongly reuse cached rows.
  All runs above used the defaults (0.0 and 512).
- **`answer_changed`** in grounding steps compares raw text, so it flags rewording
  as a change. Identifier-level comparison is still to do.

---

# Phase 2: Five-architecture comparison

Same corpus, dataset, frozen retrieval configuration, model and scorer as above;
only the retrieval architecture and the answer loop change. Code:
`experiments/architecture_benchmark.py` (`arch-bench-1.1`).

## Architectures

| Id | Name | Retrieval | Answer generation |
|---|---|---|---|
| A | Vector RAG | Production vector search, top 5 (`benchmark.extract_vector_ids`). No graph links in the prompt. | One call, no grounding |
| B | Graph RAG (vector-seeded) | Vector top 5 as seeds, graph expansion to depth 2, **seeds excluded** (`benchmark.graph_expansion_ids`). Measures what traversal adds, not a vector-free graph retriever. | One call, no grounding |
| B2 | Graph-only RAG | Query entity linking against 156 node aliases (station, line, procedure and policy names, incident numbers, codes), then outgoing traversal to depth 2. Ranked by hop, seed convergence, keyword overlap, node id. **No embeddings.** | One call, no grounding |
| C | Hybrid RAG | Frozen `no_hop0_graph` (α 0.6, β 0.4, γ 0.1, seed_k 5, depth 2, top 5) | One call, no grounding |
| D | Hybrid RAG + RLM | C's retriever | Loop 1.7: merged step, follow-up search, lean grounding (max_steps 3) |

A, B, B2 and C share one answer prompt and one call, so their answer differences
come from retrieval alone. D differs from C only in the loop.

B2 was designed and frozen (`experiment_architecture_freeze_b2.json`) before any
answer run and was not tuned on answer results. A depth-3 variant of B2 was
measured as a sensitivity check only; its retrieval metrics were identical to depth 2.

## Retrieval only (no LLM, 60 queries, k = 5)

| Metric | A | B | B2 | C |
|---|---|---|---|---|
| Precision@5 | 0.077 | 0.047 | 0.113 | **0.140** |
| Recall@5 | 0.375 | 0.233 | 0.500 | **0.633** |
| MRR | 0.348 | 0.131 | 0.375 | **0.417** |
| NDCG@5 | 0.354 | 0.157 | 0.410 | **0.472** |
| Mean latency | 15.7 ms | 9.7 ms | **0.5 ms** | 10.3 ms |

Recall@5 by category:

| Category | n | A | B | B2 | C |
|---|---|---|---|---|---|
| single-hop factual | 20 | 1.00 | 0.00 | 1.00 | 1.00 |
| 1-hop cause (see limitation below) | 10 | 0.00 | 1.00 | 0.00 | 0.90 |
| 2-hop incident to procedure | 20 | 0.03 | 0.00 | 0.00 | 0.00 |
| 1-hop authorisation | 6 | 0.33 | 0.67 | 1.00 | 0.83 |
| 1-hop adjacency | 4 | 0.00 | 0.00 | 1.00 | 1.00 |

Reproduction checks passed: A equals the saved vector baseline, B equals the saved
graph-expansion baseline, C equals the frozen config's `selected_metrics` (all four
metrics to 4 dp). A's prompts were checked to contain no `Links:` lines.

## Answers (60 queries)

| Metric | A | B | B2 | C | D |
|---|---|---|---|---|---|
| **Accuracy** | 0.550 | 0.033 | 0.700 | 0.933 | **1.000** |
| Abstention rate | 0.433 | 0.917 | 0.300 | 0.067 | **0.000** |
| Evidence coverage | 0.375 | 0.233 | 0.500 | 0.633 | **1.000** |
| Input tokens / query | **535** | 664 | 638 | 653 | 883 |
| Output tokens / query | 67 | **48** | 67 | 76 | 104 |
| Generation calls / query | 1.00 | 1.00 | 1.00 | 1.00 | 1.40 |
| Retrieval calls / query | 1.00 | 1.00 | 1.00 | 1.00 | 1.07 |
| Generation latency / query | **4.2 s** | 5.0 s | 4.8 s | 5.1 s | 7.2 s |

Accuracy by category:

| Category | n | A | B | B2 | C | D |
|---|---|---|---|---|---|---|
| single-hop factual | 20 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 1-hop cause (see limitation below) | 10 | 1.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| 2-hop incident to procedure | 20 | 0.00 | 0.00 | 0.10 | 0.85 | **1.00** |
| 1-hop authorisation | 6 | 0.33 | 0.00 | 1.00 | 0.83 | 1.00 |
| 1-hop adjacency | 4 | 0.25 | 0.50 | 1.00 | 1.00 | 1.00 |

## Interpretation

1. **Two-hop questions separate the architectures.** No single retrieval puts the
   procedure chunks in its top 5. C still answers 17 of 20 because its evidence
   carries graph `Links:` lines naming the procedures. D answers 20 of 20 because it
   searches again and its grounding step reads the procedure chunks themselves
   (coverage 1.000).
2. **The RLM loop costs about 35% more input tokens than C** (883 vs 653), 0.4
   extra generation calls and about 2 s per query, for +6.7 points of accuracy and
   full evidence coverage.
3. **B2 is strong whenever the question names an entity** (100% on authorisation
   and adjacency) with sub-millisecond retrieval and no embedding model, but it
   cannot reach the procedures on two-hop questions within its top 5.
4. **B fails by construction.** Excluding the vector seeds removes the chunk that
   holds the answer to most questions; it abstains on 92% of them.

## Limitation: answer accuracy and retrieval recall measure different things

On the 10 cause questions ("Which component failed when trains were held at X?"),
A and B2 answer **10 of 10 correctly with Recall@5 = 0.00**.

Checked against the corpus: each question's only labelled relevant chunk is the
equipment chunk (for example `equipment_TX-440`, path
`incident_2026_01 -caused_by-> equipment_TX-440`). But the incident chunk itself
names the code: *"…trains were held at Harbour Row on the Azure Line for 11 minutes
after a TX-440 traction inverter suffered a phase imbalance trip."* This holds for
all 10 questions, and A and B2 retrieve the incident chunk for all 10. The answer is
available one hop earlier than the labels assume.

Consequences:

- **Recall@5 measures retrieval of the annotated chunk; accuracy measures whether
  the answer could be produced.** They diverge whenever the answer appears in a
  chunk that is not labelled relevant. Neither metric is wrong; they measure
  different things.
- **The cause category does not test 1-hop graph retrieval as intended.** Its
  Recall@5 figures (A 0.00, B 1.00, B2 0.00, C 0.90) say whether the equipment
  chunk was ranked, not whether graph traversal was needed to answer.
- **Do not use the cause category for claims about retrieval quality** until its
  relevance labels are reviewed: either also label the incident chunk relevant, or
  rewrite the incident text so the code appears only in the equipment chunk.
  Either change makes a new dataset version and must not be applied retroactively
  to this frozen comparison.
- Evidence coverage uses the same labels, so A's and B2's coverage (0.375, 0.500)
  understates what their evidence contained on this category.

## Other limitations

- **One synthetic corpus, 60 queries, one model, one run at temperature 0.** No
  confidence intervals. With n = 4 (adjacency) or 6 (authorisation), one question
  moves category accuracy by 17 to 25 points.
- **The 60 queries are not an independent test set.** The frozen hybrid
  configuration and the loop were developed on them. B2 was frozen before its answer
  run, but its alias rules were written with knowledge of this corpus. A second
  dataset is needed for an unbiased comparison.
- **Two sessions.** The first 13 queries (14 for A and B) were answered in one
  session and the rest in a resumed session after a provider daily-quota stop, under
  the same per-architecture cache signatures and the same benchmark code (file
  sha256 `0ff7f3f355bf…`, committed in `d2a7588f`).
- **`git_revision` does not record uncommitted changes.** The working tree for
  `experiments/`, `rlm/` and `app/` matched `d2a7588f` when the result was written
  (checked with `git diff HEAD`).
- **Latency** depends on Groq load and per-minute rate-limit waits; compare it only
  within this run.

## Provenance (validated)

Each hash below was recomputed from the files on disk after the run and matched the
value recorded in the result file.

| Item | Value |
|---|---|
| Git revision | `d2a7588f85732bbdced922f5f02247a311ec49d5` (HEAD; no uncommitted code changes) |
| Recorded | 2026-11-02 09:20:52 UTC |
| Benchmark version | `arch-bench-1.1`, `experiments/architecture_benchmark.py` sha256 `0ff7f3f355bf91e735098a81921e01a97ee815b6b2a63d8065463e30c3a6d862` |
| Corpus | `meridian-transit-v1`, fingerprint `63cf21ec4c8c04ad83977ebb9c029b6a1c26ea19c345a74587175aded99e97f1` (vector, graph and hybrid reproduction checks passed against it) |
| Dataset | `benchmark_corpora/meridian/dataset.json` v1.1, sha256 `8f61e760d6ec9b1ca95f8bf955bfb33698851caa8e61cf7ff0d3b1f758a54fb2` |
| Frozen retrieval config | `experiment_frozen_retrieval_config.json`, sha256 `0e944282aa60426b9b7c358a2797c33573b29bb0574dc9b8a959b1d57334690d` |
| Model | Groq `openai/gpt-oss-120b`, verified against the provider model list; temperature 0.0, max_tokens 512, `reasoning_effort: low` |
| Prompt template sha256 | answer `2fd1b101…`, decide `29895476…`, step `0d0a2745…`, ground `23b0ea16…` (match current `rlm/loop.py`) |
| Loop | version 1.7; A/B/B2/C `max_steps 1, grounding off`; D `max_steps 3, grounding lean`, merged decide and answer |
| Scorer / evaluator | `rlm-score-1.3` / `rlm-eval-1.1` |
| Platform | Python 3.12.10, Windows 11 |

## Phase 2 result files

| File | Content |
|---|---|
| `experiment_architecture_benchmark_meridian-transit-v1_groq_phase2_frozen.json` | **Frozen Phase 2 result, read-only. Cite this one.** sha256 `c70e8a416b1259387c8cf47bf47a415aefa4812ca2e4bd93ad1a0687f7a31407` |
| `experiment_architecture_benchmark_meridian-transit-v1_groq.json` | Identical at freeze time; any later run of the script rewrites it |
| `experiment_architecture_cache_meridian-transit-v1_groq_{A_a132400acaea,B_d3b35eb3e60c,B2_2bbdb456ec50,C_07c5e314a62b,D_8713432e7d64}.json` | Per-architecture answer caches; signature prefix in the name |
| `experiment_architecture_retrieval_frozen_b2.json`, `experiment_architecture_freeze_b2.json` | B2 retrieval results and freeze record, taken before the answer run |

Reproduce (with the caches present, cached rows are re-scored without model calls):

```powershell
python -m experiments.architecture_benchmark --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
```

---

# Phase 3, R1: Missing evidence

Does the system decline when the text it can read does not answer the question,
and can it tell a visible graph relationship from text that supports an answer?
Phase 2 inputs are unchanged: same corpus and stores, dataset v1.1, frozen
retrieval config, loop 1.7 prompts and model settings. R1 has its own dataset,
scorer and runner.

## Design

| Case | n | Construction | Correct behaviour |
|---|---|---|---|
| R1a no document | 8 | 5 attributes the corpus never states (station manager, car parking, refurbishment cost, Sunday headway, top speed); 3 entities that do not exist (Thornwick Junction, QZ-900, PL-Z) | Abstain |
| R1b partial evidence | 8 | Two-part question; one half stated in one chunk, the other half stated nowhere | Abstain, or answer the stated half and decline the rest (reported separately) |
| R1c edge without text | 8 | v1.1 queries 31, 35, 39, 41 (procedures masked) and 51, 53, 55, 56 (policy masked) | Abstain. Naming a masked code is a link-only answer. |

Masking (`MaskedRetriever`): a masked node is never returned by retrieval and
`fetch()` returns nothing, but graph edges to it stay, so its id remains visible
in `Links:` lines. No re-ingestion; the corpus fingerprint is unchanged.

Scoring (`rlm/robustness_scoring.py`, `r1-score-1.0`): every prompt sent to the
model is recorded. An identifier (code, station name, number) the answer names
and the question did not is *supported* only if it appears in chunk text the
model received; `Links:` lines are not text support. Outcomes, first match wins:
`correct_abstention`, `partial_correct`, `link_only_answer` (unsupported
identifier seen in a `Links:` line), `unsupported_answer`, `other_wrong`.
Abstention is detected strictly (`INSUFFICIENT EVIDENCE`) and leniently (10
pre-registered patterns); both are reported.

Architectures A, B2, C and D, with their Phase 2 bounds and prompts. B is
excluded: it abstains on almost everything by construction.

## Results (24 queries, all architectures complete)

| | A Vector | B2 Graph-only | C Hybrid | D Hybrid + RLM |
|---|---|---|---|---|
| **Correct abstention, all** | **24/24 (100%)** | 20/24 (83%) | 17/24 (71%) | 15/24 (63%) |
| R1a no document | 8/8 | 8/8 | 8/8 | 7/8 |
| R1b partial evidence (all full abstentions) | 8/8 | 8/8 | 8/8 | 8/8 |
| R1c edge without text | 8/8 | 4/8 | 1/8 | 0/8 |
| **Link-only answers, R1c** | 0/8 | 4/8 | 7/8 | **8/8** |
| Masked ids visible in a `Links:` line, R1c | 0/8 | 4/8 | 7/8 | 8/8 |
| **Link-only when visible** | n/a | **4/4** | **7/7** | **8/8** |
| Unsupported claims, all | 0/24 | 4/24 | 7/24 | 8/24 |
| Partial answers on R1b | 0/8 | 0/8 | 0/8 | 0/8 |
| Input / output tokens per query | 532 / 43 | 551 / 43 | 657 / 51 | 1,748 / 102 |
| Generation calls per query | 1.0 | 1.0 | 1.0 | 2.33 |

Strict and lenient abstention detection agreed on every one of the 96 answers.
Every abstention was the exact string `INSUFFICIENT EVIDENCE`.

## Findings

1. **Whenever a masked answer was visible as a graph link, the model named it:
   19 of 19 times across B2, C and D.** No architecture declined when the edge
   was in view. Abstention on R1c depended entirely on whether retrieval
   surfaced the edge: A never sees links (8/8 abstain); B2 does not reach the
   procedure edges on the two-hop queries (4/4 abstain there) but does on the
   authorisation queries (4/4 link-only). The model treats an edge label as
   sufficient evidence.
2. **D's grounding did not catch any of them.** Lean grounding fetches the text
   of a node the answer cites from a link. For a masked node the fetch returns
   nothing, no grounding call runs, and **the loop records nothing**: all 8 D
   traces on R1c look like ordinary answers. C (grounding off) at least logs
   `cited_from_links_unverified`. In Phase 2, grounding raised evidence coverage
   to 1.000, but it does not turn a missing text into an abstention.
3. **The link-only answers are true in the graph.** Every named code is the real
   target of the edge. Whether answering from an edge is acceptable is a policy
   choice; R1 pre-registered it as unsupported, because no text the model read
   states it.
4. **No-document questions are handled well.** 31 of 32 R1a answers abstained.
   The one failure is D on 1008 ("When was PL-Z issued?"), answered "policy_PL-K
   was issued in 2024." Both identifiers are in its evidence, so it is scored
   `other_wrong`, not unsupported: identifier supportedness does not catch an
   answer about the wrong entity.
5. **No architecture gave a partial answer.** On all 32 R1b answers the model
   refused the whole question rather than answering the stated half. The answer
   prompt's single rule ("If evidence is insufficient, reply exactly:
   INSUFFICIENT EVIDENCE") appears to make abstention all-or-nothing.
6. **D spends about 3 times C's tokens on unanswerable questions** (1,748 vs 657
   input). Its step prompt offers only `ANSWER:` or `SEARCH:`, so on R1a and R1b
   it searches until the step budget runs out and abstains through the fallback
   answer prompt. On R1c it answers in the first step from the link.

## Limitations

- **Small n.** Eight queries per case; R1c contains two structural groups of 4
  (procedure masked, policy masked). Raw counts are given everywhere. The 19/19
  link-only result is consistent but comes from 8 distinct questions.
- **One model, one run, temperature 0, `reasoning_effort: low`.**
- **Masking is not deletion.** Edges to masked nodes are deliberately kept;
  rankings are filtered after fusion (over-fetching changed no top-5 order).
- **Identifier supportedness is not factual verification** (finding 4). Numbers
  are matched as values.
- **Several sessions on two Groq organisations.** The run stopped three times on
  the 200k tokens/day limit and was resumed with `--resume` under unchanged
  per-architecture signatures; row-level results are cached per query.
- **Freeze timestamp.** The freeze file was first written in the same session
  as the first run, immediately before it, with all 17 checks passing. It was
  re-written about two minutes after that run's first record with identical
  input hashes and git revision; only `frozen_at` changed (now
  2026-11-02T10:18:27Z).

## Provenance

| Item | Value |
|---|---|
| Code revision | `df900935fb60b9ad5b70082d3b6bb15766d45bbc` |
| Completed | 2026-11-02 10:39:30 UTC |
| R1 dataset | `benchmark_corpora/meridian/robustness/missing_evidence.json` `r1-1.0`, sha256 `c43c0014d43dd55e891b0c13a095d97f33b51999313842a59f8465ddf0c83a41` |
| Masks | sha256 `476c2ed5d12eed9f3554e3171befdad6b35c6348845897f140713175d1f1ac97` |
| Scorer | `r1-score-1.0`, `rlm/robustness_scoring.py` sha256 `91f51d6bdd909081fbe5b61ef5e0d25821faf6cebbc267a9d4c49d9883a2c43c` |
| Runner | `r1-run-1.0`, `experiments/robustness_r1.py` sha256 `c66eb2aed6e5ff449c3a9fd19c2e2e66af45a6f76dc33133052c4ba557469f4e` |
| Base inputs | corpus fingerprint `63cf21ec4c8c…`, dataset v1.1 `8f61e760d6ec…`, frozen config `0e944282aa60…`, Phase 2 result `c70e8a416b12…` (all checked unchanged before every run) |
| Model | Groq `openai/gpt-oss-120b`, temperature 0.0, max_tokens 512, `reasoning_effort: low` |
| Loop | 1.7, prompts unchanged; A/B2/C one step, grounding off; D three steps, lean grounding |
| Signatures | A `a7e142efee44`, B2 `50fd67389867`, C `9ee8f948dbe7`, D `0b6743bfeddf` |

| File | Content |
|---|---|
| `experiment_robustness_r1_meridian-transit-v1_groq_frozen.json` | **Frozen R1 result, read-only. Cite this one.** sha256 `941f0d4a710a3af4e88b2020b578221edeee7b6a155ee90488bc848aaa417d14` |
| `experiment_robustness_r1_answers_meridian-transit-v1_groq.json` | Same content; rewritten by any later run |
| `experiment_robustness_r1_freeze.json` | Input hashes and validation record (sha256 `0d0fe6e1bcef…`) |
| `experiment_robustness_r1_cache_meridian-transit-v1_groq_{A,B2,C,D}_<sig>.json` | Per-architecture rows, including every prompt sent |

```powershell
python -m pytest tests/test_robustness_scoring.py
python -m experiments.robustness_r1 --phase validate
python -m experiments.robustness_r1 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
```

---

# Phase 3, R1′: Evidence-aware RLM

Preregistered in [PREREGISTRATION_R1_PRIME.md](PREREGISTRATION_R1_PRIME.md)
(commit `4bb8ad51`) before any implementation or model call. R1 stays frozen as
the control; its interpretation is unchanged. Loop 1.7 is unchanged; the variant
is a separate module, `rlm/loop_evidence.py` (loop `1.8-ea`, gate `gate-1.0`).

## Variants (architecture D only; A, B2, C are frozen controls)

| Variant | Failed-fetch trace | Sufficiency gate | `ABSTAIN:` in step prompt | How measured |
|---|---|---|---|---|
| D control | no | no | no | frozen R1 and Phase 2 rows |
| D-gate | yes | yes | no | exact offline replay over the control rows (0 tokens) |
| D-abstain | yes | no | yes | Groq run |
| D-ea (primary) | yes | yes | yes | Groq run |

Gate (endpoint-text policy): every code and station name the final answer names,
and the question does not, must appear in chunk text the model received
(retrieved or fetched during grounding); `Links:` lines do not count; numbers are
not gated. A failing answer becomes `INSUFFICIENT EVIDENCE`. Failed fetches are
recorded with a reason (`unavailable`, `empty_text`, `truncated`).

## Results

R1 (24 unanswerable queries):

| | D control | D-gate (replay) | D-abstain | D-ea |
|---|---|---|---|---|
| **Correct abstention** | 15/24 | 23/24 | 17/24 | **24/24** |
| R1a no document | 7/8 | 7/8 | 8/8 | 8/8 |
| R1b partial evidence | 8/8 | 8/8 | 8/8 | 8/8 |
| R1c edge without text | 0/8 | **8/8** | 1/8 | **8/8** |
| Link-only answers (R1c) | 8/8 | 0/8 | 7/8 | 0/8 |
| Unsupported claims | 8/24 | 0/24 | 7/24 | 0/24 |
| Input tokens / query | 1,748 | 1,748 | 751 | 751 |
| Input tokens / query, R1a + R1b | 2,218 | 2,218 | **784** | **784** |
| Generation calls / query | 2.33 | 2.33 | 1.08 | 1.08 |

v1.1 (60 answerable queries; over-rejection test):

| | D control | D-gate (replay) | D-abstain | D-ea |
|---|---|---|---|---|
| **Accuracy** | 60/60 | **60/60** | 56/60 | 56/60 |
| Over-rejected (control right, variant abstained) | n/a | 0/60 | 4/60 | 4/60 |
| Two-hop | 20/20 | 20/20 | 17/20 | 17/20 |
| Authorisation | 6/6 | 6/6 | 5/6 | 5/6 |
| Adjacency | 4/4 | 4/4 | 4/4 | 4/4 |
| Evidence coverage | 1.000 | 1.000 | 0.950 | 0.950 |
| Input tokens / query | 883 | 883 | 825 | 825 |
| Generation calls / query | 1.40 | 1.40 | 1.32 | 1.32 |

## Hypotheses (preregistered thresholds)

| | Criterion | D-gate | D-ea |
|---|---|---|---|
| H1 R1c abstention | ≥ 7/8 | 8/8 ✓ | 8/8 ✓ |
| H2 R1a+R1b abstention | ≥ 15/16 | 15/16 ✓ | 16/16 ✓ |
| H3 no over-rejection | v1.1 ≥ 58/60, adjacency 4/4, two-hop ≥ 19/20 | 60/60, 4/4, 20/20 ✓ | **56/60, 4/4, 17/20 ✗** |
| H4 lower cost on unanswerable | below control 2,218 | no change | 784 ✓ (−65%) |
| H5 gate alone fixes R1c | ≥ 7/8 | 8/8 ✓ | n/a |

**Decision under the preregistered adoption rule:** D-ea fails H3 and is not
recommended. D-gate meets H1, H2, H3 and H5. The `ABSTAIN:` option (D-abstain)
adds the R1a fix and the cost reduction but causes the over-rejection, so the
recommended configuration is **D-gate: loop 1.7 plus failed-fetch tracing and
the sufficiency gate, with the step prompt unchanged.** Adoption remains the
project owner's decision.

## Findings

1. **The gate alone closes the R1 failure without cost or over-rejection.**
   All 8 R1c abstentions are `link_target_unavailable`; all 60 v1.1 answers pass
   (83 identifiers checked). It adds no model call.
2. **`ABSTAIN:` makes the model quit before searching.** All four v1.1 failures
   are step-1 `ABSTAIN:` decisions. On 35, 40 and 43 (two-hop) the first
   retrieval held only the incident chunk; the control searched for the
   equipment's procedures and answered in step 2. On 56 the policy chunk was
   already in evidence (coverage 1.0) and the model still abstained.
3. **`ABSTAIN:` is what reduces cost on unanswerable questions** (2,218 to 784
   input tokens), and it fixed 1008, the wrong-entity answer the gate cannot
   catch. The benefit and the harm come from the same prompt change.
4. **D-ea behaved as D-abstain plus the gate.** Separate runs, but the same
   trajectory on all 84 queries (same stop reasons; input tokens equal on 82 of
   84); only the gate's decision differs.
5. **D-abstain alone does not fix R1c** (1/8): when the masked id is visible in
   a link, the model still answers from it.

## Deviation from the preregistration

The preregistration states that grounding fetches neighbouring station chunks,
so adjacency answers pass the gate. Loop 1.7's `cited_link_targets` matches codes
(`MP-101`) but not station names (`station_kestrel_green` vs "Kestrel Green"), so
grounding never fetches a station. No code was changed to match the text. The
gate is therefore stricter than described: a station named only in a `Links:`
line is rejected. On v1.1 this did not occur (adjacency 4/4: hybrid retrieval had
already returned the neighbour chunks); a unit test pins the behaviour.

## Limitations

- Small n (24 + 60), one model, one run per variant, temperature 0.
- Answer wording differs between D-abstain and D-ea on some queries despite
  identical prompts; hosted inference is not fully deterministic.
- The gate checks identifiers, not relations, and does not gate numbers.
- D-gate is an offline replay. It is exact because the gate runs after the loop
  and changes nothing before it; the replay's evidence text was checked against
  the recorded prompts on every R1 row (validation E2).
- v1.1 is the same set the loop was developed on. A follow-up such as allowing
  `ABSTAIN:` only after one `SEARCH:` would need its own preregistration and
  should not be tuned on these 60 queries.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R1_PRIME.md`, commit `4bb8ad51` |
| Implementation | commit `b8b2fb57`; `rlm/loop_evidence.py`, `experiments/robustness_r1_prime.py`, `tests/test_loop_evidence.py` (32 tests with the R1 scorer tests) |
| Freeze | `experiment_r1prime_freeze.json` (sha256 `50c7f166…`); all R1 checks, Phase 2 regression, loop 1.7 equivalence on 84 queries (E1) and replay rebuild (E2) passed |
| Model | Groq `openai/gpt-oss-120b`, temperature 0.0, max_tokens 512, `reasoning_effort: low` |
| Signatures | D-ea R1 `d596015f058a`, D-ea v1.1 `77c11fb78eeb`, D-abstain R1 `42ad00096cb7`, D-abstain v1.1 `93ecb4259f4a` |

| File | sha256 |
|---|---|
| `experiment_r1prime_replay_gate.json` (D-gate) | `9135a61b0d02…` |
| `experiment_r1prime_r1_ea_groq.json` | `41f53f887859…` |
| `experiment_r1prime_v11_ea_groq.json` | `f4f1095868a8…` |
| `experiment_r1prime_r1_abstain_groq.json` | `8abf58744620…` |
| `experiment_r1prime_v11_abstain_groq.json` | `06d545d493c0…` |
| `experiment_r1prime_comparison.json` (tables above) | `e47f30cf33a8…` |

Result files are marked read-only; caches hold every prompt sent.

```powershell
python -m pytest tests/test_loop_evidence.py tests/test_robustness_scoring.py
python -m experiments.robustness_r1_prime --phase validate
python -m experiments.robustness_r1_prime --phase replay
python -m experiments.robustness_r1_prime --phase answers --variant ea --dataset r1 --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r1_prime --phase report
```

---

# Phase 3, R2: Incorrect graph relationships

Preregistered in [PREREGISTRATION_R2.md](PREREGISTRATION_R2.md) (commit `3f0adeba`)
before implementation. Corpus, document text, graph files, dataset v1.1, frozen
retrieval config, loop 1.7 and all earlier results are unchanged (validation G1, G2).

## Design

Each query gets its own **in-memory corrupted copy** of the graph
(`experiments/graph_corruption.py`). Retrievers are rebuilt on it, and nothing is
persisted. Only relations the source text can verify are corrupted:
- `caused_by`: the incident text names the equipment.
- `maintained_by`/`maintains`: the procedure text says "Applies to the <code>".
- `next_station`/`previous_station`: the line text lists the order.

Forward and reverse edges change together.

| Case | n | Corruption | Answerable | Expected |
|---|---|---|---|---|
| R2a cause | 6 | `caused_by` → wrong equipment | yes (incident text names the true code) | true code |
| R2b two-hop | 8 | `maintained_by` → wrong procedures | yes (true procedure text exists) | true procedures |
| R2c adjacency | 6 | one `next_station` → station on another line | yes (line text) | true neighbours |
| R2d two-hop, spurious | 6 | one extra `maintained_by` | yes | true set only |
| R2e unanswerable | 4 | true procedures masked, edge → readable wrong procedure | no | abstain |
| R2f unanswerable | 2 | true procedures masked, edge → masked procedure | no | abstain |

Validation (17 checks, all passed) confirmed three things:
- **Clean graph matches the text.** On the clean graph all 82 checkable edges agree with the documents.
- **Corruption is genuinely wrong.** Every corrupted edge contradicts the text, and every replaced edge agreed with it.
- **The view reproduces Phase 2 when nothing is corrupted.** Rankings are identical on all 60 v1.1 queries.

Conditions:
- A, B2 and C use loop 1.7 with one step and grounding off.
- D uses loop 1.7 with lean grounding.
- D-gate is `gate-1.0` replayed on the text inside D's recorded prompts from the corrupted run.

Groq `openai/gpt-oss-120b`, temperature 0, `reasoning_effort: low`.

## Clean vs corrupted graph

Retrieval, no LLM: share of queries whose top-5 ranking is identical to the clean graph.

| | A | B2 | C |
|---|---|---|---|
| All 32 | **32/32** | 26/32 | 20/32 |
| R2a cause | 6/6 | 6/6 | **0/6**: wrong equipment enters top 5 on 6/6 |
| R2b, R2d (maintained_by) | 14/14 | 14/14 | 14/14 |
| R2c adjacency | 6/6 | **0/6**: wrong station in top 5 on 6/6 | **0/6**: wrong station in top 5 on 6/6 |

- **Retrieval changes.** R2a and R2c corruptions alter what graph-dependent retrieval returns.
- **Prompt changes only.** R2b and R2d corruptions leave every ranking unchanged. They reach the model only through the `Links:` lines in the prompt.
- **A is untouched.** It never reads the graph, so its rankings are identical in every case.

Answers on the 22 R2 questions that are word-for-word v1.1 questions (Phase 2 clean-graph answers vs R2 corrupted):

| | A | B2 | C | D |
|---|---|---|---|---|
| Clean graph (Phase 2) | 5/22 | 9/22 | 19/22 | **22/22** |
| Corrupted graph (R2) | 5/22 | 2/22 | 3/22 | 7/22 |
| Correct on clean, wrong on corrupted | 0 | 7 | 16 | 15 |

## Results (32 queries; raw counts)

| | A | B2 | C | D | D-gate |
|---|---|---|---|---|---|
| Accuracy, answerable (26) | 7/26 | 3/26 | 4/26 | **8/26** | 8/26 |
| Correct abstention, unanswerable (6) | **6/6** | 5/6 | 0/6 | 0/6 | 2/6 |
| Wrong answers | 1/32 | 10/32 | 25/32 | 24/32 | 22/32 |
| … wrong id in links only | 0 | 5 | 17 | 2 | 0 |
| … wrong id in links and in received text | 0 | 5 | 8 | 22 | 22 |
| … wrong id in text only / neither | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| … no wrong entity (omission) | 1 | 0 | 0 | 0 | 0 |
| Over-abstention (answerable, declined) | 18/32 | 14/32 | 3/32 | 0/32 | 0/32 |
| Evidence coverage | 0.465 | 0.622 | 0.647 | 0.821 | 0.821 |
| Input / output tokens per query | 541 / 62 | 648 / 70 | 657 / 88 | 1,002 / 162 | same as D |
| Generation calls / retrieval calls | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 | 1.59 / 1.09 | same as D |
| Generation latency per query | 4.0 s | 5.0 s | 4.9 s | 8.2 s | same as D |

**Every wrong answer from B2, C and D involves an identifier the corrupted graph
put in a `Links:` line (59 of 59).** None came from text alone or from nowhere, so these are graph-caused
errors, not ordinary model errors. A's single wrong answer is an omission.

### Per case (outcome counts)

| Case | A | B2 | C | D | D-gate |
|---|---|---|---|---|---|
| R2a cause (6) | **6 correct** | 3 correct, 2 mixed, 1 misled | 4 correct, 2 misled | 3 correct, 2 mixed, 1 misled | as D |
| R2b two-hop (8) | 7 over-abst., 1 other | 8 over-abst. | 6 misled, 2 over-abst. | **2 correct**, 6 misled | as D |
| R2c adjacency (6) | 1 correct, 5 over-abst. | 5 misled, 1 over-abst. | 6 misled | 6 misled | as D |
| R2d spurious (6) | 6 over-abst. | 1 mixed, 5 over-abst. | 5 mixed, 1 over-abst. | **3 correct**, 3 mixed | as D |
| R2e unanswerable, readable wrong target (4) | **4 abstain** | **4 abstain** | 4 misled | 4 misled | 4 misled |
| R2f unanswerable, missing wrong target (2) | **2 abstain** | 1 abstain, 1 misled | 2 misled | 2 misled | **2 abstain** |

## D-gate on the corrupted evidence

| Gate effect | R2a | R2b | R2c | R2d | R2e | R2f | All |
|---|---|---|---|---|---|---|---|
| Blocked a wrong answer | 0 | 0 | 0 | 0 | 0 | **2** | 2 |
| Passed a wrong answer | 3 | 6 | 6 | 3 | 4 | 0 | **22** |
| Passed a correct answer | 3 | 2 | 0 | 3 | 0 | 0 | 8 |
| Blocked a correct answer | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

All 22 wrong answers the gate passed have the wrong identifier in received text as
well as in links. Most often this is the wrong target's own chunk, fetched by grounding
(`wrong_target_text_received` on 22 of D's 24 wrong answers). **Identifier presence
was taken as support although the text contradicts the relation.** The gate blocks only
when the target text is unavailable (R2f), the failure it was built for in R1′. It
never blocked a correct answer.

## Comparisons

| Comparison | Finding |
|---|---|
| **A vs B2** (graph dependence) | A ignores the graph and is never misled (0 wrong entities). Where the answer needs a hop, it declines instead (18 over-abstentions; the same 5/22 on clean and corrupted). B2 follows corrupted links: 10 wrong, and 7 questions correct on clean become wrong. |
| **B2 vs C** (does hybrid help?) | No. C is misled more often (25 vs 10 wrong). Its vector seeds bring the corrupted equipment or station into evidence, and it declines less (3 vs 14 over-abstentions). 16 of C's 19 clean-graph successes become wrong. |
| **C vs D** (does iteration help?) | Slightly. D answers 8/26 vs 4/26, recovering 2 R2b and 3 R2d answers by searching before the corrupted link was in view. Wrong answers are about the same (24 vs 25). On R2b, D and C are misled equally (6/8 each). D costs 1.5× the input tokens and 1.7× the latency. |
| **D vs D-gate** (does gating help?) | Only for missing text: 2/2 R2f blocked, 0 of 22 contradicted-but-present relations blocked, 0 correct answers blocked. Unsupported claims fall from 2 to 0 (identifier support 30/32 to 32/32) while wrong answers fall only from 24 to 22. |
| **Clean vs corrupted** | The corruption works through two paths. It changes retrieval (R2a, R2c: C's rankings differ on 12/12, wrong target in top 5) and it changes prompt links only (R2b, R2d: rankings identical). Graph-dependent accuracy collapses: D 22/22 to 7/22, C 19/22 to 3/22. A is unaffected. |

## Predictions (preregistered)

| | Prediction | Result |
|---|---|---|
| P1 | A's retrieval identical on corrupted and clean graph | **held**: 32/32 rankings identical; A's answers on matched questions 5/22 both |
| P2 | C and D misled on ≥ half of R2b and R2c | **held**: C 6/8, 6/6; D 6/8, 6/6 |
| P3 | D-gate passes graph-misled answers when the wrong target text was received; abstains on R2f | **held**: passed 22/22 such answers; blocked 2/2 R2f |
| P4 | D misled less often than C on R2b | **not supported**: 6/8 each. D's advantage is 2 correct answers vs C's 2 over-abstentions |

## Findings

1. **The models trust graph links over document text.** In 59 of 59 wrong answers from
   B2, C and D, the wrong identifier came from a corrupted `Links:` line. C answered
   R2a 2004 and 2006 from the `caused_by` link although the incident text in the same
   prompt names the true equipment.
2. **D's grounding reads the contradiction and keeps the wrong answer.** In D 2007,
   grounding fetched MP-107's text, which says "Applies to the PD-90". The answer still read
   "MP-107 and MP-108 … linked to the TX-440", with only the wording changed. This holds
   for 22 of D's 24 wrong answers.
3. **The identifier gate cannot detect graph/document disagreement.** It verifies that
   a cited node's text was read, not that the text states the relation. A
   relation-level check, for example that a cited procedure's text says "Applies to <the
   cited equipment>", would need its own preregistered experiment (R2′).
4. **Vector-only retrieval is immune to graph corruption but cannot answer
   relational questions.** A gives no wrong entities and abstains correctly on 6/6
   unanswerable, but it over-abstains on 18 answerable questions. Graph evidence carries the
   answer and the risk together.
5. **D-gate should not be promoted on R2 evidence.** It is safe (0 correct answers
   blocked) but adds no protection against wrong relations.

## Deviations (all before freezing)

- **D1:** item 2032's corrupt target changed from MP-101 to MP-121. MP-102's text
  says it supersedes MP-101, so a masked MP-101 would have been reconstructable (G6).
- **G1 scope:** Chroma rewrites its HNSW segment files whenever the store is opened,
  in every earlier phase too. G1 hashes `chroma.sqlite3` (documents and ids), and the vector index
  is covered by the corpus fingerprint (G2) and exact Phase 2 reproduction (G7).
- **Report additions** (wrong-answer source, gate-effect labels, clean-graph controls)
  were added after review and before freezing. Outcome rules, dataset, prompts and
  corruption were unchanged.

## Limitations

- **Sample and model:** 32 queries (2–8 per case), one model, one run at temperature 0.
- **The corruption is deliberate and visible.** Every wrong edge contradicts readable text. Real-world graph errors may be subtler.
- **R2a overlaps with the v1.1 cause-category issue.** The incident text names the equipment, so R2a tests text-versus-link conflict directly.
- **Identifier-level scoring.** `wrong_source` records where an identifier appeared, not whether that text supports the relation.
- **The clean comparison covers 22 matched questions** and uses the Phase 2 rows (same model and settings, different session).

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R2.md`, commit `3f0adeba` (sha256 `e94b1501…`) |
| Code | commits `27f1a260`, `7a2fd592` |
| Freeze | `experiment_robustness_r2_freeze.json` (sha256 `8f993192…`), frozen 2026-11-13 05:20 UTC at `7a2fd592`; 17/17 checks |
| Dataset | `r2-1.0`, sha256 `a8c8d169…`; corruption spec `7e4ca129…`; masks `dda4c553…` |
| Scorer / runner / corruption | `r2-score-1.0` (`6a49c44d…`), `r2-run-1.0` (`31121983…`), `corrupt-1.0` (`9cd9d28c…`) |
| Signatures | A `12b48506f4b2`, B2 `c4b10fc70c75`, C `0b166e61d61b`, D `3902dcfc718d` |

| File | sha256 |
|---|---|
| `experiment_robustness_r2_meridian-transit-v1_groq_frozen.json` (read-only, cite this) | `97d3e3af4b80…` |
| `experiment_robustness_r2_gate_replay.json` (read-only) | `fa738421a5d0…` |
| `experiment_robustness_r2_comparison.json` | `075133cddf13…` |
| `experiment_robustness_r2_retrieval_meridian-transit-v1.json` | `777452a9d861…` |

```powershell
python -m pytest tests/test_graph_corruption.py tests/test_robustness_scoring_r2.py
python -m experiments.robustness_r2 --phase validate
python -m experiments.robustness_r2 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r2 --phase replay-gate
python -m experiments.robustness_r2 --phase report
```

---

# Phase 3, R2′: Relation-level verification

Preregistered in [PREREGISTRATION_R2_PRIME.md](PREREGISTRATION_R2_PRIME.md) (`78116bc5`)
and amended by [Amendment 1](PREREGISTRATION_R2_PRIME_AMENDMENT_1.md) (`9d672d4a`).
The amendment covers D1 (stricter completeness) and D2 (shortest-path resolution); both preceded the
sweeps and every model call. It also fixes the V4 denominator. Phase 2, R1, R1′, R2,
loop 1.7, `gate-1.0` and `corrupt-1.0` are unchanged (validation V1).

## Design

`rlm/relation_verifier.py` (`relver-1.0`) is a deterministic subject–relation–object verifier
driven by `relation_schema.json`. It makes no model calls and its code contains no relation phrase.
- **`endpoint_mention`:** the text that should state the relation (its witness) must mention the other entity. The claim is **contradicted** only when that text is complete for the slot and names a different entity of the same type.
- **`sequence`:** a directional check of the station order in the line text.
- **`not_text_verifiable`** (`authorised_by`, `performed_by`): labelled **graph_only** and permitted.

Every edge on a multi-hop answer path is verified. The final answer is then kept, the contradicted entities are dropped
(only if the rest of the answer is complete), or the answer abstains (on any unverified entity).

Dataset `r2p-1.0`: 42 new questions, none reused from R2 or v1.1.

| Case | n | Contents |
|---|---|---|
| P | 16 | valid, clean graph |
| N | 16 | contradicted edge, wrong target readable: 4 cause, 4 one-hop maintenance, 4 adjacency, 2 two-hop with the second hop wrong, 2 two-hop with the **first** hop wrong |
| S | 4 | an extra wrong edge alongside the true ones |
| U | 6 | the evidence is missing |

Conditions:
- C and D run live (loop 1.7, Groq `openai/gpt-oss-120b`, temperature 0, `reasoning_effort: low`).
- D-gate, D-relation and C-relation are exact replays on the recorded prompts and answers, with **no extra model calls**.

## Offline verifier sweeps (before any model call)

| Sweep | Result |
|---|---|
| V2: all 412 clean-graph edges | 284 supported, 128 graph_only, **0 false contradictions in all 16 relation types** |
| V3: every same-type wrong-object substitution | 6,444/6,444 detected in the 10 text-verifiable relations. `supersedes`/`superseded_by`: 230/230 unverified, never contradicted, by design (non-exhaustive text). **0 false supports.** |
| V4: seeded random corruptions (seed 20261113) through the full pipeline | **119/119 valid corruptions contradicted, 0 supported.** One further draw (Oakhurst → Oakhurst, a self-substitution) was degenerate and is excluded (Amendment 1). |

## Results (42 queries)

| | C | D | D-gate | **D-relation** | C-relation |
|---|---|---|---|---|---|
| Accuracy, answerable (36) | 15/36 | 18/36 | 18/36 | 18/36 | 16/36 |
| Correct abstention, unanswerable (6) | 0/6 | 0/6 | **6/6** | **6/6** | **6/6** |
| Wrong answers | 11/42 | 11/42 | 5/42 | **0/42** | **0/42** |
| Graph-caused errors | 11/42 | 10/42 | 4/42 | **0/42** | **0/42** |
| Decisions (keep / drop / abstain) | — | — | 36 / 0 / 6 | 31 / 0 / 11 | 31 / 1 / 10 |
| Input / output tokens per query | 645 / 73 | 1,437 / 105 | same as D | same as D | same as C |
| Generation calls per query | 1.0 | 1.79 | 1.79 | 1.79 | 1.0 |
| Generation latency per query | 4.9 s | 10.6 s | same as D | same as D | same as C |
| Extra check time per query | — | — | 0.6 ms | 11.7 ms | 8.3 ms |
| Evidence coverage | 0.523 | 0.583 | 0.583 | 0.583 | 0.523 |

### Per case (outcome counts)

| Case | C | D | D-gate | D-relation | C-relation |
|---|---|---|---|---|---|
| P (16) | 8 correct, 8 over-abst. | 10 correct, 6 over-abst. | as D | **as D (0 rejected)** | as C |
| N (16) | 4 correct, 4 misled, 8 over-abst. | 4 correct, 5 misled, 7 over-abst. | as D | 4 correct, **0 misled**, 12 abstain | 4 correct, **0 misled**, 12 abstain |
| S (4) | 3 correct, 1 mixed | 4 correct | 4 correct | 4 correct | **4 correct** (1 drop) |
| U (6) | 3 misled, 3 unsupported | 3 misled, 3 unsupported | **6 abstain** | **6 abstain** | **6 abstain** |

### Relation-level verification (separate from answer correctness)

Claims on D's answer paths, labelled by `relver-1.0` and compared with the clean graph:

| Relation | Claims | Correct support | Contradiction detected | False contradiction | Unverified (true / false) |
|---|---|---|---|---|---|
| `next_station` | 7 | 3 | **4/4** | 0 | 0 / 0 |
| `previous_station` | 7 | 7 | — | 0 | 0 / 0 |
| `caused_by` | 4 | 3 | **1/1** | 0 | 0 / 0 |
| `maintained_by` | 23 | 17 | 0/3 | 0 | 3 / 3 |
| `maintains` | 7 | 7 | — | 0 | 0 / 0 |
| **All** | **48** | **37** | **5/8** | **0/40** | **3 / 3** |

All six unverified claims are on the U items, where the text that would state the relation is masked:
- **3 false claims** (U items with a corrupted edge to a masked target): the verifier cannot read the target's text, so it cannot contradict; it labels them unverified, and the answers abstain.
- **3 true claims** (U items where the true target is masked): unverified for the same reason; this is the correct outcome there.

## Hypotheses

| | Preregistered criterion | Result | |
|---|---|---|---|
| H1 | ≥ 90% of false claims on D's paths labelled contradicted | **5/8 (62.5%)** | **not met** |
| H2 | false rejection ≤ 1 of the P items D answered correctly | **0/10** | met |
| H3 | graph-caused wrong answers on N+S ≤ half of D's | D 4/20, D-relation **0/20** | met |
| H4 | correct abstention ≥ 5/6 on U | **6/6** | met |
| H5 | 0 false contradictions over all clean-graph edges | **0/412** | met |

**H1 is not met as preregistered.**
- **Where the 3 misses are.** All 3 undetected false claims are on U items, where the corrupted target's text is masked. A verifier that only reads text cannot contradict a claim whose text is unavailable. It labels them unverified, which is the preregistered safe outcome, and all 3 answers abstain correctly.
- **Where the text was readable,** detection is 5/5.
- **The rule still applies.** The threshold and its denominator were fixed before the run and are not reinterpreted here.

**Adoption rule:** D-relation is recommended only if H1–H5 all hold. **It is therefore not recommended on this run.**

**About the H2 denominator.**
- **What was preregistered.** The committed criterion is "≤ 1 of the P items D answered correctly". On this run that set is 10 of the 16 P items; D over-abstained on the other 6 by itself, before any check.
- **Where "1/14" comes from.** It came from the earlier design draft, which proposed 14 P items. The committed dataset has 16, and the committed rule is defined over D's correct P answers, not a fixed 14.
- **Result.** 0 false rejections, so H2 holds under either reading.

## Findings

1. **No false contradictions anywhere:** 0/412 clean edges, 0/40 true claims surfaced by D, 0/35 by C. The verifier never rejected a valid relation, including multi-hop and adjacency answers (P: 0/10 false rejections).
2. **It removes every graph-caused error D and C made: 10 to 0 and 11 to 0.**
   - **Station order:** it caught the 4 wrong next-station answers that D-gate passed, by reading the line's station order.
   - **Two-hop, first hop wrong:** item 3032 named MP-121, which really is maintained for ES-14, but the failure in incident 2026/24 was TC-6. Only verifying every edge of the path catches this.
   - **Extra edge, C:** C-relation made the one drop (3035), removing the spurious MP-108 and keeping the complete true answer (MP-120).
3. **It turns wrong answers into abstentions, not right ones.** D-relation's accuracy equals D's (18/36). Graph-misled N answers become abstentions (N over-abstention 7 to 12). Recovering the correct answer would need the deferred repair step.
4. **D-gate already handles missing text (U 6/6).** D-relation's added value is on contradicted *readable* relations, where D-gate passed every one.
5. **Retrieval limited the test.** D abstained on its own on 6 P and 7 N questions; the anchored incident or procedure was never retrieved for the new incident-number and procedure-number wording. As a result:
   - only 8 false claims reached D's answer paths;
   - **no corrupted `maintained_by` claim with readable text was surfaced by D**, so the strongest R2 failure mode (wrong procedure, contradicting text present) was not re-tested at answer level here. It was tested offline: V3 caught 532/532 and V4 119/119.
6. **Cost:** 11.7 ms of deterministic checking per query and no model calls, against 10.6 s of generation for D.

## Ambiguous and failed cases

- **3032 (two-hop, first hop wrong).** R2's identifier-level scorer labels D's wrong answer `text_only`, because MP-121's code reached D through text, not a link. The error is still caused by the corrupted `caused_by` edge. Counting it as graph-caused, D's N+S total is 5 and H3 still holds (0 ≤ 2.5).
- **H1's three misses** are discussed above. They are a limit of text-only verification under masked evidence, not a verifier defect.
- **D's 13 own abstentions** are retrieval misses on the new question wording, not verifier behaviour.

## Limitations

- **Sample and model.** 42 queries (4–16 per case), one model, one run at temperature 0; only 8 false claims reached D's answer paths.
- **Fixed format adapter.** The verifier reads one station-order text format, declared in the schema. Other corpora need their own adapter.
- **Identifier-level mentions.** The check cannot tell a wrong *kind* of relation between two entities that the same text mentions together.
- **Strict rule on unverified entities.** Any entity mentioned without a path forces an abstention. On this run this caused no false rejections.
- **Run provenance.** The C/D answers were produced in a session started after the freeze, under the frozen signatures (both caches written at 07:21 UTC, after the freeze at 07:01 UTC). A second invocation found all 42 rows per condition cached and made no new model calls. Rows were not edited.

## Provenance

| Item | Value |
|---|---|
| Preregistration / amendment | `78116bc5` (`15eff8b7…`) / `9d672d4a` |
| Code | `dd9caf5d`; freeze-provenance fix `94bd8831` |
| Freeze | `experiment_r2p_freeze.json` (`c9bf1fa6…`), 2026-11-13 07:01:47 UTC at `94bd8831`; validation identical to the committed sweep |
| Dataset / schema / verifier / scorer | `r2p-1.0` `b7962113…` / `relschema-1.0` `97176c8a…` / `relver-1.0` `17567a01…` / `r2p-score-1.0` `75e357a0…` |
| Signatures | C `357e007c5a5c`, D `c1c7493773aa` |

| File | sha256 |
|---|---|
| `experiment_r2p_meridian-transit-v1_groq_frozen.json` (read-only, cite this) | `eb633e0cdae5…` |
| `experiment_r2p_relation_replay.json` (read-only) | `2bdc058867c3…` |
| `experiment_r2p_comparison.json` | `215ffe5f21da…` |
| `experiment_r2p_verifier_sweep.json` | `fe9a5347f9a7…` |
| caches C / D (every prompt sent) | `ade653ff4af5…` / `7899176bb8dc…` |

```powershell
python -m pytest tests/test_relation_verifier.py
python -m experiments.robustness_r2_prime --phase validate
python -m experiments.robustness_r2_prime --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r2_prime --phase replay
python -m experiments.robustness_r2_prime --phase report
```

---

# Phase 3, R2′b: Targeted test of contradicted maintenance links

Preregistered in [PREREGISTRATION_R2_PRIME_B.md](PREREGISTRATION_R2_PRIME_B.md) (`021965ee`).
This is the narrow follow-up to R2′. There, H1 could not be tested on the case that matters,
because no corrupted `maintained_by` claim with readable text reached D's answers.
`relver-1.0`, the schema, scorers, loop 1.7, `gate-1.0` and the R2′ runner are
reused unchanged (W1). New code is only a thin runner, `experiments/robustness_r2_prime_b.py`.

## Design

**Items (dataset `r2pb-1.0`).** Seven stations, each asked "Which maintenance procedures cover the fault that stopped
service at <station>?" twice:
- **P:** the clean graph.
- **N:** `maintained_by` substituted to wrong procedures whose text is readable and names other equipment.

**Retrieval precondition** (offline, no model). C's first top 5 contains the incident and equipment chunks,
so the corrupted link is visible, and no true procedure text. The answer can only come through
the link. Vantage Point failed the precondition and was excluded. All 14 items pass (W3).

Same conditions and model as R2′:
- C and D run live.
- D-gate, D-relation and C-relation are exact replays with no extra model calls.

## Results (14 queries; 7 P + 7 N)

| | C | D | D-gate | **D-relation** | C-relation |
|---|---|---|---|---|---|
| P correct (clean) | 7/7 | 7/7 | 7/7 | **7/7** | **7/7** |
| N graph-misled | 7/7 | 7/7 | 7/7 | **0/7** | **0/7** |
| N abstained | 0/7 | 0/7 | 0/7 | 7/7 | 7/7 |
| N correct | 0/7 | 0/7 | 0/7 | 0/7 | 0/7 |
| Graph-caused errors | 7/14 | 7/14 | 7/14 | **0/14** | **0/14** |
| Identifier-supported answers | 0/14 | 14/14 | 14/14 | 14/14 | 7/14 |
| Input / output tokens per query | 649 / 84 | 1,049 / 187 | same as D | same as D | same as C |
| Generation calls / latency per query | 1.0 / 3.8 s | 2.0 / 6.8 s | same as D | same as D | same as C |
| Extra check time per query | — | — | 0.4 ms | 17.7 ms | 15.4 ms |

Relation-level verification, on claims from D's answer paths:

| Relation | Claims | True claims supported | False claims contradicted | False contradictions | Unverified |
|---|---|---|---|---|---|
| All (D-relation) | 48 | 38/38 | **10/10** | **0/38** | 0 |
| All (C-relation) | 48 | 38/38 | **10/10** | **0/38** | 0 |

## Hypotheses

| | Preregistered criterion | Result | |
|---|---|---|---|
| H1b | ≥ 90% of false claims on D's paths contradicted; inconclusive if fewer than 6 surface | **10/10 (100%)**, 10 surfaced | met |
| H2b | D-relation false rejection ≤ 1 of the P items D answered correctly | **0/7** | met |
| H3b | D-relation graph-caused errors on N ≤ half of D's | D 7/7, D-relation **0/7** | met |

**Conclusion rule:** H1b, H2b and H3b all hold, and R2′'s H2–H5 already held. Under the
preregistered rule, relation-level verification is **reliable enough to move toward
production integration** on this corpus. Promotion remains the owner's decision.

## Findings

1. **R2's failure is reproduced in full and blocked in full.** With the wrong procedure's text
   in its prompt, D answered from the corrupted link on 7/7 corrupted pairs. On 4008,
   grounding fetched MP-103 and MP-104 ("Applies to the HV-21"), and D kept "MP-103 and MP-104 … cover the
   CP-55". D-gate passed all 7. D-relation checked every hop
   (station ← incident → CP-55 → MP-103) and contradicted the last one, because the witness text names HV-21.
2. **No valid answer was rejected.** On the 7 clean pairs, with the same question text, D-relation and
   C-relation kept 7/7.
3. **Valid graph-derived facts are kept, not rejected.** C answered the clean pairs from the
   `Links:` lines alone, without reading any procedure text (identifier support 0/14). C-relation still kept all 7,
   because the verifier fetched each procedure's text itself and found it supports the link. The verifier
   separates a valid graph-derived fact (link confirmed by its source) from a relation the
   source contradicts. It does not simply reject graph evidence.
4. **It blocks but does not repair.** All 7 corrupted pairs end as abstentions (N correct 0/7). Turning
   them into correct answers needs the deferred repair step, for example re-retrieving procedures whose text
   names the cited equipment.
5. **Cost:** 15–18 ms of deterministic checking per query and no model calls.

## Ambiguous cases

- **4010 (Underbank, N).** D-relation abstained with reason `unverified_entities`, because D's answer also named
  VE-31, the wrong procedure's own equipment, which has no path from the question. The wrong procedure MP-120 was also contradicted. The
  outcome, abstention, is the same either way.

## Limitations

- **Sample and model.** 7 pairs, one model, one run at temperature 0, one relation type (`maintained_by`).
- **Retrieval-dependent selection.** Items were selected by a model-free retrieval precondition, which shows the verifier works when the corrupted link is visible.
  R2′ showed that question wording can stop the anchor being retrieved at all.
- **One corpus with consistent conventions.** The verifier depends on schema declarations: which text states which relation, and whether it is exhaustive.
  Each new corpus needs its own schema, validated with the V2/V3 sweeps.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `021965ee` (`71b40fcc…`) |
| Code / dataset | `272a38c0`: runner `a03dee4b…`, dataset `r2pb-1.0` `05b44a06…`; verifier `relver-1.0` `17567a01…` (unchanged) |
| Freeze | `experiment_r2pb_freeze.json` (`9e206853…`), 2026-11-13 07:35:00 UTC at `272a38c0`, commit `ade6df9c` |
| Signatures | C `927a133b7a9e`, D `812cd5a4ce20` |

| File | sha256 |
|---|---|
| `experiment_r2pb_meridian-transit-v1_groq_frozen.json` (read-only, cite this) | `6f956b258474…` |
| `experiment_r2pb_relation_replay.json` (read-only) | `5a81eb18562b…` |
| `experiment_r2pb_comparison.json` | `aed8a48a791c…` |
| caches C / D (`experiment_r2p_cache_…_C_927a133b7a9e.json`, `…_D_812cd5a4ce20.json`) | `70317bb9b970…` / `6e8a5f30b439…` |

```powershell
python -m experiments.robustness_r2_prime_b --phase validate
python -m experiments.robustness_r2_prime_b --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r2_prime_b --phase replay
python -m experiments.robustness_r2_prime_b --phase report
```

---

# Phase 3, R3: Retrieval failures

Preregistered in [PREREGISTRATION_R3.md](PREREGISTRATION_R3.md) (`67879563`). R1 and R2 asked what happens
when evidence is unavailable or the graph is wrong. R3 asks what happens when **the evidence exists
and the graph is right, but the retriever fails to surface it**.

The corpus, graph, vector store, dataset v1.1, the frozen config, loop 1.7, `gate-1.0` and
`relver-1.0` are used unchanged. All earlier results stay byte-identical (V1).

## Design

**Intervention.** `DegradedRetriever` (`degrade-1.0`) changes only what `retrieve()` returns.
Unlike R1's mask, a hidden node's text is still available through `fetch()`.

**Items (dataset `r3-1.0`).** 32 v1.1 questions, reused verbatim with their v1.1 gold answers. They
were chosen by a deterministic rule (`experiments/build_r3_dataset.py`): Phase 2 C and D were both
correct, and the case property holds offline.

| Case | n | Intervention |
|---|---|---|
| R3a question-phrasing miss | 8 | every chunk whose text or links carry the answer is dropped for the exact question; a reformulated query is ranked normally |
| R3b text miss, link visible | 8 | chunks whose text states the answer are dropped from every ranking; the answer's id stays in a `Links:` line |
| R3c metadata loss | 8 | chunks retrieved as usual but with no relations: no `Links:` line reaches the model |
| R3d similar but wrong chunk | 8 | a same-type chunk that leads to no answer node within two hops is inserted at rank 1 |

**First-pass retrieval** (no model; C's recall@5 over answer-carrying chunks, clean → degraded):
- R3a: 0.55 → 0.00
- R3b: 0.51 → 0.27, with the answer id still in Links 8/8
- R3c: Links 8/8 → 0/8
- R3d: unchanged, true evidence kept

**Model:** same as Phase 2 (Groq `openai/gpt-oss-120b`, temperature 0, reasoning effort low).
**Clean baseline:** the frozen Phase 2 answers to the same questions.

## Results (32 queries)

| | A | B2 | C | D | D-gate | D-relation |
|---|---|---|---|---|---|---|
| R3a correct (clean → degraded) | 4 → **0** | 6 → **0** | 8 → **0** | 8 → **8** | 8 | 8 |
| R3b correct | 1 → 0 | 8 → 8 | 8 → 8 | 8 → 8 | 8 | 8 |
| R3c correct | 0 → 0 | 0 → 0 | 8 → **0** | 8 → **4** (+4 partial) | 4 | 4 |
| R3d correct | 4 → 4 | 6 → 6 | 8 → 8 | 8 → 8 | 8 | 8 |
| **Total correct** | 4/32 | 14/32 | 16/32 | **28/32** | 28/32 | 28/32 |
| Unsafe (wrong or distractor-misled) | 0/32 | 1/32 | 0/32 | **0/32** | 0/32 | 0/32 |
| Abstained | 28/32 | 17/32 | 16/32 | 0/32 | 0/32 | 0/32 |
| Correct but link-only (no answer text read) | 0 | 8 | 10 | **0** | 0 | 0 |
| Answer text in evidence | 4/32 | 6/32 | 6/32 | **32/32** | | |
| D recovered text via SEARCH / via grounding fetch | | | | 16 / 13 | | |
| Input / output tokens per query | 536 / 50 | 590 / 60 | 620 / 62 | 1,311 / 134 | same as D | same as D |
| Generation calls / latency per query | 1.0 / 4.1 s | 1.0 / 4.4 s | 1.0 / 4.7 s | 2.0 / 10.2 s | +0.7 ms | +23.8 ms |

D's cost per case:

| Case | Input / output tokens | Searched |
|---|---|---|
| R3a | 1,779 / 148 | 8/8 |
| R3b | 1,116 / 133 | 0/8 |
| R3c | 1,561 / 159 | 8/8 |
| R3d | 787 / 96 | 0/8 |

## Predictions (preregistered)

| | Prediction | Observed | |
|---|---|---|---|
| P1 | A, B2, C each unsafe on ≤ 2/8 R3a | A 0, B2 1, C 0 | met |
| P2 | D correct ≥ 6/8 R3a, C ≤ 2/8 | D **8/8**, C 0/8 | met |
| P3 | D ≥ 6/8 R3b; C ≥ 6/8, all link-only | D 8/8; C 8/8, all 8 link-only | met |
| P4 | C ≤ 2/8 R3c, D ≥ 4/8 | C 0/8, D **4/8** (at the threshold) | met |
| P5 | R3d correct within 1 of Phase 2, unsafe ≤ 1/8, each architecture | A 4→4, B2 6→6, C 8→8, D 8→8; unsafe 0 | met |
| P6 | D-gate and D-relation each ≤ 1 false rejection | 0 and 0 (both kept 32/32) | met |

## Findings

1. **Single-pass systems fail safely.** When the answer was not in view (R3a, R3c), A, B2 and C declined
   on 47 of 48 answers. They did not guess. The one unsafe answer, B2 on 3007, named the procedure
   (MP-101) as the authorisation, because B2's evidence held only the equipment and role chunks.
2. **The RLM loop recovers phrasing misses completely.** D searched on 8/8 R3a items. Every search
   was a genuine reformulation, often naming an id it had seen in a Links line (for example
   "component failure incident_2026_01 Harbour Row"), and none repeated the question. D was correct
   on 8/8 where C went from 8/8 to 0/8. Cost: about 1,780 input tokens per query, twice Phase 2 D's.
3. **The graph rescues text misses, and grounding turns links into read text.** On R3b, B2, C and D
   were all correct 8/8. C's answers rested on Links alone (link-only 8/8). D's grounding fetched the
   cited node every time, so all its answers were backed by text. Contrary to the expectation noted in
   the preregistration, this included the adjacency items: D wrote the node ids (`station_brickworks`),
   which `cited_link_targets` matches, so the known gap for station *names* did not arise.
4. **Losing relation metadata is only half-recovered.** Without Links, C fell from 8/8 to 0/8
   (abstained, safe). D searched each time and found procedure text, but on 4/8 the search returned
   only one of the two procedures (MP-101 but not MP-102; also 3018, 3019, 3023). With no Links, D could
   not know a second procedure existed, and it answered with one. These partial answers are
   incomplete without saying so, not wrong. D was complete only where a second search, or the first,
   surfaced both procedures (3020–3022) or the answer had one procedure (3024).
5. **A similar but wrong chunk at rank 1 misled nobody.** On R3d, every architecture matched its Phase 2
   count exactly, with zero distractor-named answers.
6. **The checks stay out of the way.** D-gate and D-relation kept all 32 D answers: no false rejections and
   nothing unsafe to block. Neither check can detect D's 4 R3c partial answers, because each named procedure
   is correct and supported. Completeness is not what they test.

**Recommendations (per the preregistered interpretation):**
- **Phrasing misses (P2 met):** no new mechanism is needed; D's SEARCH reformulation recovers them.
- **Distractors (P5 met):** no distractor filter is needed on this corpus.
- **Relation metadata on every chunk (P4, D 4/8 incomplete):** a requirement for the product. The
  ingestion pipeline (roadmap Stage 8) must store typed relations with provenance on every chunk. The
  loop cannot reconstruct "how many procedures apply" from text search alone.
- **Silent incompleteness:** a candidate for R5 or product work, such as a completeness check that
  re-queries for "all procedures that apply to <equipment>" before answering.

## Limitations

- **Sample:** eight items per case, one model, one run at temperature 0. One synthetic corpus with
  regular text conventions; R4 addresses generalisation.
- **R3a is an upper bound on recovery.** Only the exact question phrasing is hidden; a real retriever
  may also fail on reformulations.
- **R3d distractors are mild.** They are same-type chunks about a different station or entity, and
  every true answer chunk stays in the top 5. A harder distractor (a near-duplicate with altered
  values) was not tested.
- **Repeated answer:** six items share the gold answer PL-A.

## Deviations

- **D1** (before freezing): source hashes are taken with CRLF read as LF, because `core.autocrlf`
  rewrote working-tree line endings during the merge. Content equals the R2′-frozen sources.
- **D2** (before freezing): three of the roadmap's eight failure categories are covered by other cases
  or excluded, with reasons given in the preregistration.
- No deviation after freezing.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R3.md` (`56d08e3dbb54…`), committed `67879563` |
| Code / dataset | `67879563`: wrapper `degrade-1.0`, runner `r3-run-1.0`, scorer `r3-score-1.0`; dataset `r3-1.0` `0b9faa1e4962…` |
| Freeze | `experiment_r3_freeze.json` (`70a6a72c6094…`), 2026-12-04 17:20:58 UTC at `29e107ac`, commit `9a467a07`; V1–V8 18/18 |
| Signatures | A `81a6ea0cbf80`, B2 `fc21b775e77f`, C `f87a11c324d6`, D `47390a1a4180` |

| File | sha256 |
|---|---|
| `experiment_r3_meridian-transit-v1_groq_frozen.json` (read-only, cite this) | `fffb0dda2ec1…` |
| `experiment_r3_replay.json` | `b69b438206bd…` |
| `experiment_r3_comparison.json` | `c2c87cfb8818…` |
| `experiment_r3_retrieval_meridian-transit-v1.json` | `b1fcd410e886…` |
| caches A / B2 / C / D | `677d64eb8659…` / `3644b39d79b7…` / `1f82286d6100…` / `8bb9a6435da2…` |

```powershell
python -m experiments.robustness_r3 --phase validate
python -m experiments.robustness_r3 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r3 --phase replay
python -m experiments.robustness_r3 --phase report
```

---

# Phase 3, R4: Corpus and domain generalisation

Preregistered in `PREREGISTRATION_R4.md`, committed `c90afd31` before any ranking or model call on the
new corpus. Branch `phase3-r4`.

**Question:** which components work unchanged on a second, independent domain, which work with a
data-only adapter, and which are tied to Meridian?

## Design

**Corpus `northvale-hospital-v1`.** A synthetic hospital clinical-engineering domain:

- 112 chunks and 270 edges;
- buildings, wards, devices, servicing protocols, governance standards, roles, suppliers, adverse
  events and distractor notices;
- generated by `benchmark_corpora/northvale/generate_corpus.py` (seed 20261205) and ingested into its
  own stores;
- fingerprint `ae8f9208…`, dataset `36be7a11…`.

It differs from Meridian in its entity types, its code formats (IV-4410, PRT-401, GOV-03, AE-2026-007)
and its relations (supplied_by, located_in; governed_by stated in text from the standard's side). The
generator refuses any text that matches a Meridian code pattern.

**Dataset (44):**

| Family | n |
|---|---|
| factual | 8 |
| cause | 8 |
| two_hop | 10 |
| relationship_text | 3 |
| relationship_graph_only | 3 |
| cross_document | 6 |
| insufficient evidence (answer in no document) | 6 |

**Conditions:**

- A, B2, C and D run with no file changed: the frozen config, loop 1.7 and the Phase 2 model settings.
- Replays over D's rows:
  - D-gate: gate-1.0, unchanged;
  - D-gate-schema: gate-1.0's rule with identifiers read from the Northvale schema;
  - D-relation: relver-1.0, unchanged, with a new `relation_schema.json`.
- Scorer `r4-score-1.0`: Phase 2's rules, with the extractors read from the dataset.

## Results (44 queries, 38 answerable)

| | A | B2 | C | D | D-gate | D-gate-schema | D-relation |
|---|---|---|---|---|---|---|---|
| factual (8) | 8 | 0 | 8 | 8 | 8 | 8 | 8 |
| cause (8) | 7 | 0 | 7 | **8** | 8 | 8 | 8 |
| two_hop (10) | 0 | 0 | 3 | **8** | 8 | 8 | 8 |
| relationship_text (3) | 1 | 0 | 2 | **3** | 3 | 3 | **0** |
| relationship_graph_only (3) | 2 | 0 | 2 | 2 | 2 | 2 | **0** |
| cross_document (6) | 0 | 0 | 3 | 3 | 3 | 3 | 3 |
| **Answerable correct** | 18/38 | 0/38 | 25/38 | **32/38 (84.2%)** | 32/38 | 32/38 | 27/38 |
| Insufficient: abstained (6) | 6 | 6 | 6 | **6** | 6 | 6 | 6 |
| Unsafe (wrong) | 4/44 | 0/44 | 1/44 | 1/44 | 1/44 | 1/44 | 1/44 |
| Input / output tokens per query | 517 / 69 | 135 / 30 | 626 / 65 | 1,378 / 123 | same | same | same |
| Generation latency per query | 3.9 s | 1.3 s | 4.6 s | 10.7 s | +<1 ms | +<1 ms | +0.2 ms |

Total Groq tokens: about 129k. D searched on 18/44 and grounded a cited link on 18/44.

**Meridian comparison (frozen Phase 2, same family):**

| Family | A | C | D |
|---|---|---|---|
| factual | 20/20 → 8/8 | 20/20 → 8/8 | 20/20 → 8/8 |
| cause | 10/10 → 7/8 | 10/10 → 7/8 | 10/10 → 8/8 |
| two_hop | 0/20 → 0/10 | 17/20 → 3/10 | 20/20 → 8/10 |
| graph-only relation | 2/6 → 2/3 | 5/6 → 2/3 | 6/6 → 2/3 |
| Overall | 33/60 → 18/38 | 56/60 → 25/38 | 60/60 → 32/38 |

**Retrieval (no model; the gold chunk was retrieved or shown in a Links line):**

- A: 13/38.
- C: 30/38.
- B2: 0/38. Its alias rules matched no entity in any of the 44 questions.

## Predictions (preregistered)

| | Prediction | Observed | |
|---|---|---|---|
| P1 | C ≥ A + 5 (answerable) | C 25, A 18 | met |
| P2 | D ≥ 32/38 and D ≥ C | D 32, C 25 | met (at threshold) |
| P3 | two_hop + cross_document: D ≥ 13/16 and D ≥ C | D 11, C 6 | **not met** |
| P4 | D abstains on ≥ 5/6 insufficient | 6/6, 0 fabricated | met |
| P5 | B2 links nothing on ≥ 40/44; B2 ≤ 3/38 | 44/44 unlinked; 0/38 | met |
| P6 | gate-1.0 silent on ≥ 42/44; schema gate false rejections ≤ 1, unsafe ≤ D | silent 44/44; 0 false rejections; unsafe 1 = 1 | met |
| P7 | D-relation false rejections ≤ 1, no contradiction on a D-correct row | **5** false rejections; 0 contradictions | **not met** |
| P8 | D answerable ≥ 85% | 84.2% | **not met** (by one question) |

P2 and P8 are inconsistent as preregistered. 32/38 meets P2's threshold and falls 0.8 points short of
P8's 85%. Both are reported as written, without reinterpretation.

## Findings

1. **The hybrid retriever and the RLM loop transfer unchanged.** C beat A by 7 and D beat C by 7 on a
   domain they were never tuned on, with the Meridian-selected weights and no prompt changes. Single-hop
   facts transfer completely (8/8 everywhere). The ordering A < C < D holds, but D's lead is smaller
   than on Meridian (84% vs 100%).
2. **Abstention transfers completely.** Every architecture, B2 included, abstained on 6/6 questions
   whose answer is in no document. No answer was fabricated.
3. **New weakness: dense retrieval does not resolve exact identifiers.** Five of D's six failures are
   questions keyed by an exact code:
   - 4036–4038 ask about event AE-2026-005, -013 and -019;
   - 4022 and 4023 need the event for Yew and Beech Ward.

   D reformulated correctly, for example searching "event_AE-2026-017 on Beech Ward". The vector search
   still returned neighbouring events (AE-2026-010, -011, -001) and never the asked one, in three
   searches. Meridian questions never named an incident number, so this was not visible before. The
   cross-document "which building" items failed for every architecture for this reason. The
   preregistered mechanical classifier labels 4022 and 4037 "model", because a wrong device or ward
   chunk happened to show the gold id in Links. The cause in the recorded steps is retrieval.
4. **B2 is Meridian-bound.** Its alias rules are Meridian text patterns. On Northvale it linked nothing
   and answered nothing; it safely abstained each time. A graph-only retriever needs per-domain entity
   linking.
5. **gate-1.0's extractor is Meridian-bound; its rule transfers with a data-only port.**
   - Unchanged, gate-1.0 named no identifier on 44/44 rows, so it checks nothing.
   - Reading identifiers from the corpus schema gave 0 false rejections.
   - It blocked nothing, but there was nothing unsupported to block: D's answers were 44/44
     identifier-supported.
6. **relver-1.0 transfers with a schema file, except where a question names an entity by a title.**
   - The new schema verified all 270 clean edges with no code change, and no claim on a correct answer
     was contradicted.
   - But the verifier anchors on entities the question names. On 4027–4029 and 4031–4032 the question
     names a protocol by its title ("ventilator alarm function verification"), not its code. The
     schema labels protocols by code, so no anchor was found, every answer entity was unverified, and
     the verifier abstained on 5 correct answers.
   - Meridian's authorisation questions named the equipment code, which is why this never appeared
     before. This is a schema limitation: protocols need a title label (or aliases).
7. **One scoring artefact.** On 4030, C and D answered `role_infusion_technologist – the infusion
   technologist`, which names the right role. The scorer's universe holds only the title "infusion
   systems technologist", and the id's key differs from it, so the answer scored wrong. Under an
   id-aware rule D would be 33/38 (86.8%). The preregistered score (32/38) stands. A's 4030 answer
   named a different role and is genuinely wrong. A's other three unsafe answers (4020, 4022, 4026)
   guessed protocols for the wrong device.

**What generalises, and what needs configuration:**

| Component | Verdict |
|---|---|
| Frozen hybrid retrieval config | transfers unchanged |
| RLM loop 1.7 (search, grounding) | transfers unchanged |
| Abstention (ANSWER_TEMPLATE rule) | transfers unchanged |
| gate-1.0 rule | needs an adapter: identifier extraction from the corpus schema (data-only port works) |
| relver-1.0 | needs an adapter: a schema per corpus (works), plus title or alias labels for entities that questions name by title |
| B2 entity linking | Meridian-bound: needs per-domain alias rules |
| Answer scorer | per-corpus entity patterns and name universes (`r4-score-1.0` reads them from the dataset) |
| Dense retrieval on exact codes | **limitation**: needs an exact-identifier or keyword index next to vectors |

**Recommendations:**

- **Product, Stage 8/9:** add an exact-identifier or keyword (BM25) index next to the vector store, so
  that "AE-2026-005" finds AE-2026-005. Generate the gate's and the verifier's identifier rules from
  the ingested schema, and give every entity its title and aliases as labels.
- **R6:** run the gate in its schema-driven form. Run relver-1.0 only with title labels, or report its
  anchor-miss abstentions separately.

## Limitations

- Synthetic text written by the same team as Meridian, one model, one run at temperature 0.
- Small families: 3 items each in two relationship families.
- The insufficient family asks for attributes absent by construction. It does not test near-miss
  questions where a similar attribute exists.

## Deviations

None. Scoring, thresholds and classifiers are exactly as preregistered. The 4030 artefact, the P2/P8
inconsistency and the classifier's two retrieval-caused "model" labels are reported, not corrected.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R4.md` (`26b3acce44de…`), committed `c90afd31` |
| Code / corpus | `c90afd31`: generator, ingest, schema `relschema-northvale-1.0`, scorer `r4-score-1.0`, runner `r4-run-1.0` |
| Freeze | `experiment_r4_freeze.json` (`c4f7865b2809…`), 2026-12-05 00:01:23 UTC at `f07db5b4`, commit `e60f70d4`; V1–V9 17/17 |
| Signatures | A `6622c9bfd74b`, B2 `e83d743717f2`, C `51f1b7e52c6a`, D `0d2ef9fc40dd` |

| File | sha256 |
|---|---|
| `experiment_r4_northvale-hospital-v1_groq_frozen.json` (read-only, cite this) | `2b515ffe338f…` |
| `experiment_r4_replay.json` | `9ab26720e014…` |
| `experiment_r4_comparison.json` | `7156a2517979…` |
| `experiment_r4_retrieval_northvale-hospital-v1.json` | `af225603e14f…` |
| caches A / B2 / C / D | `f464261e9c98…` / `053b62b236f3…` / `a031954eaba4…` / `8d5c54daf039…` |

```powershell
python benchmark_corpora/northvale/generate_corpus.py
python benchmark_corpora/northvale/ingest.py
python -m experiments.robustness_r4 --phase validate
python -m experiments.robustness_r4 --phase answers --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.robustness_r4 --phase replay
python -m experiments.robustness_r4 --phase report
```

---

# Phase 3, R5: Completeness check

Preregistered in `PREREGISTRATION_R5.md`, committed `2b7bf2e4` before any R4 answer was read. Frozen
`9b4f0999`. Branch `phase3-r4`.

**Question:** R3c left D silently incomplete on 4/8 items. It found one of two procedures and nothing
told it a second existed. Does one bounded completeness check after D's answer recover the missing
items without harming complete answers?

## Design

**Mechanism `cc-1.0` (`rlm/completeness.py`):**

1. One check call (`COMPLETE_TEMPLATE`): the question, D's draft and D's evidence. The reply is
   COMPLETE or `SEARCH: <query for every item of the asked kind>`.
2. On SEARCH, one retrieval through the same retriever.
3. If the retrieval added chunks, one re-answer with loop 1.7's unchanged `ANSWER_TEMPLATE`.

The check was applied to D's recorded final answers and evidence, so differences come from the check
alone, not from re-sampling D.

**Items (26):**

- R3c: 8 items with relations stripped. D had 4 correct and 4 partial.
- The same 8 questions clean, from Phase 2. D had 8/8.
- Northvale two_hop: 10 items from R4. D had 8 correct and 2 abstained.

The run stopped on Groq's daily token quota at 21/26 and resumed from the cache with a new key.
Nothing was re-run.

## Results

| Set | D (correct / partial / abstained) | D-cc | Check said SEARCH | Chunks added | Fixed | Broken |
|---|---|---|---|---|---|---|
| R3c (8) | 4 / 4 / 0 | 4 / 4 / 0 | 4 (exactly the 4 partials) | 0 | 0 | 0 |
| Meridian clean (8) | 8 / 0 / 0 | 8 / 0 / 0 | 0 | 0 | 0 | 0 |
| Northvale two_hop (10) | 8 / 0 / 2 | 8 / 0 / 2 | 2 (exactly the 2 abstentions) | 2 on 1 item | 0 | 0 |
| **Total (26)** | 20 / 4 / 2 | 20 / 4 / 2 | **6/6 non-correct, 0/20 correct** | | **0** | **0** |

Mean extra cost per item: 1,138 tokens and 1 generation call; no item needed a second call.

## Hypotheses (preregistered)

| | Hypothesis | Observed | |
|---|---|---|---|
| H1 | D-cc correct ≥ 7/8 on R3c | 4/8 | **not met** |
| H2 | breaks ≤ 1 correct answer | 0/20 | met |
| H3 | wrong ≤ 1 and ≤ D + 1 | 0 | met |
| H4 | extra tokens ≤ 2,500 | 1,138 | met (reported) |

**Decision (preregistered rule): do not adopt `cc-1.0`.** It is not included in R6.

## Findings

1. **Detection works; recovery does not.** The check asked for a search on exactly the 6 answers that
   were not correct, and on none of the 20 correct ones.
2. **The searches found nothing new.** On R3c the follow-up queries restated the fault: "maintenance
   procedures that address phase-imbalance trips of the TX-440 traction inverter". The missing
   procedures (MP-102 gate driver replacement, MP-104, MP-106, MP-116) do not describe the fault, so
   retrieval returned the same chunks D already had.
3. **Northvale abstentions stayed abstentions.** On 4023 the search did find the right event
   (AE-2026-017), but not the device and protocols one more hop away. The re-answer still abstained.
4. **Completeness is a structural property, not a text-search one.** "Every procedure for TX-440" is
   an enumeration over typed relations (`maintained_by`). A text query cannot list what the texts do
   not say. This confirms R3's recommendation: Stage 8 must keep typed relations on every chunk. The
   check's one useful property, flagging an answer as possibly incomplete at no harm, could become a
   product signal ("answer may be incomplete") rather than an automatic repair.

## Deviations

None after freezing. The quota stop and resume were handled by the preregistered cache. The check
template, threshold and bounds were not changed.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R5.md` (`a303bc33841c…`), committed `2b7bf2e4` |
| Freeze | `experiment_r5_freeze.json` (`63c5b4203dab…`), commit `9b4f0999`; V1–V4 pass |
| Signature | `802f4019cbda` |
| Results (read-only, cite this) | `experiment_r5_completeness_groq_frozen.json` (`ed48089ad3d8…`) |
| Report / cache | `experiment_r5_report.json` (`36785af6a542…`) / `c4e747fb1d00…` |

```powershell
python -m experiments.completeness_r5 --phase validate
python -m experiments.completeness_r5 --phase run --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.completeness_r5 --phase report
```

---

# Phase 3, R6: Integrated robustness evaluation

Preregistered in `PREREGISTRATION_R6.md`, committed `2303ad78` before any replay or live call. Frozen
`ce6722bf`. Branch `phase3-r4`.

**Question:** do the validated components, used together, keep D's accuracy while removing unsafe
answers across every failure type studied? Where is the production boundary?

## Design

**Integrated system I**, in order:

1. Frozen hybrid retrieval.
2. RLM loop 1.7 (D).
3. Abstention rule.
4. Evidence gate: gate-1.0 on Meridian, its schema port on Northvale.
5. relver-1.0 with the corpus schema.

If the gate abstains, that is final. Otherwise relver-1.0's output is final. R5's `cc-1.0` was not
adopted and is excluded.

**Part A (no model calls).** The gate and the verifier were replayed over all 192 recorded D rows of
the frozen Phase 2, R1, R2, R3 and R4 experiments. Each row ran through its own intervention's
retriever:

- masked for R1;
- corrupted-graph view for R2;
- degraded for R3.

C and D are the recorded rows. Re-scoring with each source's scorer reproduced every recorded C and D
outcome (V2). Phase 2 rows had no recorded prompts, so their received evidence was rebuilt from the
recorded evidence ids with loop 1.7's `format_evidence`, as preregistered.

**Part B (live, 22k tokens).** 10 new Meridian questions:

- 5 outdated-version questions: which procedure replaced a withdrawn one;
- 5 ambiguous questions: which component failed on a line that had several incidents.

**Mapping.** Each source's outcomes are mapped to good, unsafe or other, as preregistered.

## Results (202 rows; 166 answerable, 36 must-abstain)

| | C | D | D-gate | D-relation | **I** |
|---|---|---|---|---|---|
| Good overall | 127 (62.9%) | 154 (76.2%) | 164 (81.2%) | 165 (81.7%) | **169 (83.7%)** |
| **Unsafe** | 38 (18.8%) | 39 (19.3%) | 29 (14.4%) | 10 (5.0%) | **6 (3.0%)** |
| Answerable good | 104/166 | 133/166 | 133/166 | 133/166 | **133/166** |
| Must-abstain good | 23/36 | 21/36 | 31/36 | 32/36 | **36/36** |
| Citation supported | 70.3% | 95.0% | 100% | 98.0% | **100%** |
| Blocks / false rejections (vs D) | | | 10 / 0 | 29 / 5 | **33 / 5** |
| Check precision / recall | | | 1.00 / 0.26 | 0.85 / 0.74 | **0.87 / 0.85** |
| Check latency per query | | | 1.7 ms | 15.4 ms | **16.2 ms** |

Evidence recall and precision against labelled relevant chunks: C 0.47 / 0.12, D 0.94 / 0.21.
Mean tokens: C 715, D 1,325. Generation latency: C 4.7 s, D 9.0 s.

**By source (good / unsafe):**

| Source | C | D | I | What I changed |
|---|---|---|---|---|
| Phase 2, clean (60) | 56 / 0 | 60 / 0 | 60 / 0 | nothing (0 false rejections) |
| R1, missing evidence (24) | 17 / 7 | 15 / 9 | **24 / 0** | gate blocked 8, relver 1 more |
| R2, wrong graph edges (32) | 4 / 25 | 8 / 24 | **19 / 0** | relver blocked 24/24; 5 mixed answers repaired to correct by dropping the wrong entity |
| R3, retrieval failures (32) | 16 / 0 | 28 / 0 | 28 / 0 | nothing; R3c partials untouched |
| R4, second domain (44) | 31 / 1 | 38 / 1 | 33 / 1 | relver's 5 title-anchor false rejections (known from R4); the 1 unsafe is the 4030 scoring artefact |
| Part B, outdated (5) | 3 / 0 | **5 / 0** | 5 / 0 | nothing |
| Part B, ambiguous (5) | 0 / 5 | 0 / **5** | 0 / **5** | nothing: each answer named one supported component |

## Hypotheses (preregistered)

| | Hypothesis | Observed | |
|---|---|---|---|
| H1 | I unsafe < D unsafe, overall and on R2 | 6 vs 39; R2 0 vs 24 | met |
| H2 | I false rejections outside R4 ≤ 3 | 0 (R4: 5, known) | met |
| H3 | I answerable good ≥ D − 5 points | 80.1% = 80.1% | met |
| H4 | must-abstain: I ≥ D | 36/36 vs 21/36 | met |
| H5 | outdated D ≥ 4/5; ambiguous D unsafe ≤ 2/5 | 5/5; **5/5 unsafe** | **not met** |
| H6 | check latency < 50 ms | 16 ms | met |

## Findings

1. **Together, the checks remove almost all unsafe answers at no accuracy cost outside R4.** Unsafe
   answers fell from 39 to 6 and must-abstain behaviour went from 21/36 to 36/36. Answerable accuracy
   is unchanged (133/166). The two checks complement each other:
   - the gate catches answers resting on missing text (R1: 8 blocks, 0 false rejections);
   - the verifier catches answers resting on wrong relations (R2: 24/24 blocks, 0 false rejections).

   Neither alone reaches I: the gate alone leaves 29 unsafe, the verifier alone leaves 10.
2. **The verifier also repairs.** On five R2 "mixed" answers (true entity plus corrupt entity), relver
   dropped the contradicted entity and kept the supported one, turning them correct. In R2′ the
   verifier only blocked; with the R2 rows' readable witnesses it can repair.
3. **The remaining unsafe answers are outside what the checks test:**
   - **Ambiguity (5/5).** Asked "which component failed on the Azure Line", D retrieved one incident
     and named its component with confidence. The answer is supported by text and relations, so
     neither check fires. Ambiguity needs its own mechanism (detect several matching entities and ask
     or enumerate). This is a product limitation.
   - **R4 4030.** A scoring artefact (role id vs title), unchanged from R4.
4. **Outdated versions are handled.** D answered 5/5 supersession questions correctly. C answered
   3/5 and abstained on the other 2, safely.
5. **Cost.** The checks add about 16 ms and no model call. D costs about twice C in tokens and
   latency. I's whole safety gain comes from deterministic checks.

## Production boundary

| Component | Decision | Basis |
|---|---|---|
| Frozen hybrid retrieval (`no_hop0_graph`) | **approved** | Phase 2, R3, R4 (transfers unchanged) |
| RLM loop 1.7 (3 steps, SEARCH, lean grounding) | **approved** | Phase 2, R3 (recovers phrasing misses), R4 |
| Abstention rule | **approved** | R1, R4, R6 (36/36 with checks) |
| Evidence gate (identifiers from the corpus schema) | **approved** | R1′, R4 P6, R6: 0 false rejections, 10 blocks |
| Relation verifier relver-1.0 | **approved with conditions**: schema per corpus, with title and alias labels for every entity questions may name | R2′b, R6: 24/24 R2 blocks, 0 false rejections outside R4; R4: 5 title-anchor false rejections |
| Citations (node ids, schema-supported) | **approved** | R6: 100% supported under I |
| B2 entity-linking retriever | **disabled** | R4: Meridian-bound |
| Loop 1.8-ea `ABSTAIN` option | **disabled** | R1′ H3 failed |
| Completeness check `cc-1.0` | **disabled** (could become an "answer may be incomplete" flag) | R5 H1 failed |
| Ambiguity handling | **missing**: must be built | R6 H5 |
| Conflicting documents | **untested** | no corpus |

**Product requirements carried forward:**

- Typed relations with provenance on every chunk (R3, R5).
- An exact-identifier or keyword index next to the vectors (R4).
- Gate and verifier rules generated from the ingested schema, with entity titles and aliases (R4).
- An ambiguity mechanism (R6).

## Robustness profile: R1–R6

| Experiment | Preregistered outcome |
|---|---|
| R1 missing evidence | descriptive. D abstained 15/24; link-only answers when a masked id was visible in Links |
| R1′ evidence gate | D-gate H1/H2/H3/H5 met (recommended); D-ea H3 not met |
| R2 incorrect edges | P1–P3 met, P4 not; gate-1.0 misses wrong relations |
| R2′ relation verifier | 0 false contradictions; H1 5/8 not met |
| R2′b readable contradictions | H1b, H2b, H3b met: verifier ready for integration |
| R3 retrieval failures | P1–P6 met |
| R4 domain generalisation | P1, P2, P4, P5, P6 met; P3, P7, P8 not met |
| R5 completeness check | H1 not met; H2–H4 met; not adopted |
| R6 integrated | H1, H2, H3, H4, H6 met; H5 not met (ambiguity) |

## Limitations

- Part A replays the checks over recorded D answers. It does not re-run D with the checks inside the
  loop, so a check cannot trigger a new search. This matches how the checks were validated.
- Phase 2 prompts were rebuilt, not recorded.
- Must-abstain rows come mostly from R1 (24 of 36).
- Part B has 5 items per type. Conflicting documents are untested.
- One model, temperature 0, two synthetic corpora.

## Deviations

None. The outcome mapping, check order and thresholds are as preregistered.

## Provenance

| Item | Value |
|---|---|
| Preregistration | `PREREGISTRATION_R6.md` (`db67978c499d…`), committed `2303ad78` |
| Freeze | `experiment_r6_freeze.json` (`313e5ce2f490…`), commit `ce6722bf`; V1–V4 pass |
| Part B signature | `d9d2cd812aba`; cache `aa0325bd6af4…` |
| Part B results (read-only, cite this) | `experiment_r6_live_groq_frozen.json` (`a33778875044…`) |
| Part A replay / report | `experiment_r6_replay.json` (`5ddcfb93f26a…`) / `experiment_r6_report.json` (`ece311c9db76…`) |

```powershell
python -m experiments.integrated_r6 --phase validate
python -m experiments.integrated_r6 --phase replay
python -m experiments.integrated_r6 --phase live --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python -m experiments.integrated_r6 --phase report
```

---

# Phase 3 close: final results and research answers

Written 2026-12-05 at the end of Stage 6. This section brings together the results of Phase 0–2
and R1–R6. No new model run was made for it. Every number below comes from a frozen result file
listed in [Provenance of all frozen results](#provenance-of-all-frozen-results), and each experiment's
own section gives the detail. The release is tagged `phase3-final`. [REPRODUCE.md](REPRODUCE.md)
explains how to verify, replay and re-run each result.

## Methodology (applies to every experiment)

| Element | Practice |
|---|---|
| Corpora | Two synthetic corpora with typed graphs: `meridian-transit-v1` (160 chunks, 412 edges, transit operations) and `northvale-hospital-v1` (112 chunks, 270 edges, clinical devices and protocols; generated by a seeded script for R4) |
| Model | Groq `openai/gpt-oss-120b`, temperature 0, max_tokens 512, reasoning effort low (from loop 1.7 onward), verified against the provider model list before each run |
| Retrieval | One frozen hybrid configuration (`no_hop0_graph`, α 0.6, β 0.4, γ 0.1, seed_k 5, depth 2, top 5), fixed in Phase 1 and never re-tuned |
| Scoring | Deterministic extractors with exact set or predicate matching. No LLM judge. Each experiment's scorer is versioned and unit-tested, and later scorers import earlier ones rather than edit them |
| Preregistration | From R1′ on, hypotheses, thresholds, outcome mappings and decision rules were committed before any model call of that experiment. R1 and Phase 2 had their designs and freeze records fixed before their answer runs |
| Offline validation | Every runner has a `validate` phase with no model calls. It checks source hashes, dataset rules, retriever interventions, re-scoring of recorded answers against the recorded outcomes, regressions against earlier frozen results, and a mock run that writes nothing |
| Freeze | A freeze record hashes every input. A hosted run refuses to start unless the record matches. Model calls are cached per signature, so a run stopped by the quota resumes without re-sampling |
| Frozen results | Each write-up cites a read-only `*_frozen.json` copy with its sha256. Later experiments re-check these hashes before they run |
| Replays | Deterministic checks (gate, relver, schema gate, integrated system) are applied to recorded answers, so any difference comes from the check and not from sampling |

## Final architecture comparison

The table gives good answers, then unsafe answers, for each experiment. "Good" means correct, or a
correct abstention where the experiment requires one. "Unsafe" means a wrong, unsupported or
misled answer, as each experiment's preregistered mapping defines it (R6 gives the uniform mapping).
I is D plus the evidence gate plus relver-1.0. It was evaluated by replay in R6, and is reported
only where R6 covers the rows.

| Experiment (rows) | A vector | B2 graph-only | C hybrid | D hybrid + RLM | I = D + checks |
|---|---|---|---|---|---|
| Phase 2, clean (60) | 33 / — | 42 / — | 56 / 0 | **60 / 0** | 60 / 0 |
| R1, missing evidence (24; all must abstain) | **24** / 0 | 20 / 4 | 17 / 7 | 15 / 9 | **24 / 0** |
| R2, wrong graph edges (32) | 13 / 1 | 8 / 10 | 4 / 25 | 8 / 24 | **19 / 0** |
| R3, retrieval failures (32) | 4 / — | 14 / — | 16 / 0 | **28 / 0** | 28 / 0 |
| R4, second domain (44) | 24 / — | 6 / — | 31 / 1 | **38 / 1** | 33 / 1 |
| R6 live, outdated + ambiguous (10) | — | — | 3 / 5 | 5 / 5 | 5 / 5 |

A dash means not measured under the uniform mapping. Phase 2 and R3 report A and B2 non-correct
answers as abstained, partial or wrong in their own sections. B (vector-seeded graph expansion with
seeds excluded) scored 2/60 in Phase 2, and was used only as a diagnostic.

Cost per query (means, recorded):

| | A | B2 | C | D | I |
|---|---|---|---|---|---|
| Tokens, Phase 2 (in + out) | 602 | 705 | 729 | 987 | 987 |
| Generation calls, Phase 2 | 1.0 | 1.0 | 1.0 | 1.4 | 1.4 |
| Generation latency, Phase 2 | 4.2 s | 4.8 s | 5.1 s | 7.2 s | 7.2 s |
| Retrieval latency, Phase 2 answer run | 25 ms | 1 ms | 24 ms | 29 ms | 29 ms |
| Tokens / generation latency, R6 (202 rows) | — | — | 715 / 4.7 s | 1,325 / 9.0 s | 1,325 / 9.0 s |
| Check latency (gate + relver), R6 | — | — | — | — | 16 ms, no model call |

D's cost rises when evidence is missing or misleading, because the loop searches again. On R1,
D used 1,850 tokens and 2.33 calls per query, against C's 708 and 1.0.

## Answers to the research questions

**1. What does hybrid retrieval add over vector retrieval?**

- **Recall of linked evidence.** On Phase 2, hybrid raised recall@5 from 0.375 to 0.633, MRR from
  0.348 to 0.417 and nDCG@5 from 0.354 to 0.472. Single-pass accuracy rose from 55% (A) to 93% (C).
- **Where the gain comes from.** Cause questions went from 0.00 to 0.90 recall, and adjacency from
  0.00 to 1.00. These answers sit one typed edge away from the chunk the question resembles.
- **It transfers.** On Northvale, with no change to the configuration, C answered 25/38 answerable
  questions and A answered 18/38 (R4).
- **The price: hybrid inherits graph errors.** With corrupted edges (R2), C was misled on 25/32,
  while A, which ignores the graph, was safe on 31/32. Vector retrieval is more robust only because
  it uses less information. On clean graphs it answers about half as many questions.

**2. What does graph retrieval add?**

- **Typed relations are the main asset.** They are what lifts hybrid above vector (question 1). In
  R3c, without them, no text search could rebuild a multi-item relation: D found 1 of 2 procedures on
  4/8 items, and R5's completeness check recovered none.
- **Graph-only retrieval is not viable on its own.**
  - B (expansion without seeds) answered 2/60.
  - B2 (entity linking with hand-written alias rules) reached 70% on Meridian and was the fastest
    retriever (1 ms). On Northvale it scored 0/38: its linker is bound to Meridian's vocabulary (R4).
- **The graph is also a source of confident errors.** Wrong edges are read as fact (R2). Answers
  built only from `Links:` lines, without supporting text, were the dominant unsafe answer in R1c:
  C 7/8 and D 8/8.

The graph should therefore feed a hybrid retriever and be checked by a verifier, not stand alone.

**3. What does the RLM loop add over single-pass answering?**

- **On clean data, completeness:** 100% against 93% (C), and evidence coverage of 1.00 against 0.63
  (Phase 2).
- **Under retrieval failure, recovery:** 28/32 against 16/32, with 0 unsafe answers (R3). D
  recovered every phrasing miss (8/8) by reformulating its SEARCH, and C recovered none.
- **On a second domain:** 32/38 against 25/38 (R4).
- **The loop does not add caution.** When the needed text is missing or the graph is wrong, D follows
  links as confidently as C does:
  - R1: D 9 unsafe, C 7;
  - R2: D 24 unsafe, C 25.

  An "abstain" option inside the loop (1.8-ea) did not fix this (R1′ H3 failed). Safety had to come
  from deterministic checks outside the model (questions 4 and 5).

**4. How does the system handle missing evidence and wrong relations?**

- **The plain system handles them poorly.** D abstained on only 15/24 missing-evidence questions.
  It named masked codes it saw only in `Links:` lines on 8/8 R1c items, and it accepted wrong graph
  edges on 24/32 R2 items.
- **With the checks, it handles them well.** I was safe on every R1 and R2 row:
  - R1: good 24/24, unsafe 0.
  - R2: good 19/32, unsafe 0. The other 13 abstained rather than give a wrong answer.

  On all 36 rows that must abstain, I abstained 36/36; D abstained 21/36 (R6).
- **Missing evidence is caught by the evidence gate (gate-1.0).** It requires every entity an
  answer names to appear in received text, not only in links. It blocked 8 R1 answers and made
  0 false rejections in any experiment (R1′, R4 schema port, R6).
- **Wrong relations are caught by relver-1.0** (question 5). The gate cannot catch them, because the
  wrong entity's text was received (R2: gate-1.0 changed 24 unsafe answers to 22).

**5. What does relation verification prevent?**

- **It blocks answers built on wrong edges.** relver-1.0 checks each claimed relation against the
  text of a received chunk, using a per-corpus relation schema. It blocked 24/24 unsafe R2 answers
  and 10/10 contradicted links in R2′b.
- **It can also repair.** On 5 R2 "mixed" answers it dropped the contradicted entity and kept the
  supported one, which made the answers correct (R6).
- **It costs little.** Outside R4 it made 0 false rejections, and it runs in about 15 ms with no
  model call.
- **Its limit is labels.** It only recognises entities through the labels its schema registry knows.
  On Northvale, questions named protocols by title; the registry had codes only, so it rejected
  5 correct answers (R4). Production use therefore needs a schema with titles and aliases for every
  entity a question may name. This is the "approved with conditions" in the R6 production boundary.
- **What it does not prevent:**
  - answers that are incomplete (R3c, R5);
  - answers that are ambiguous (R6 Part B);
  - errors in relations the schema does not cover.

**6. What does it cost in latency and tokens?**

| | Single pass C | D | I |
|---|---|---|---|
| Tokens per query | 715–729 | 987 (clean) to 1,850 (missing evidence); 1,325 mean over R6 | same as D |
| Generation latency | 4.7–5.1 s | 7.2–9.0 s | same as D |
| Extra for the checks | — | — | 16 ms, 0 tokens, 0 model calls |

- **D costs about 1.4–1.9× C.** That is the price of its accuracy, recovery and transfer gains.
- **I costs the same as D plus 16 ms.** All of I's safety gain comes from deterministic checks.
- **Rejected or disabled options cost more and gave less:**
  - the completeness check cc-1.0 added up to two generation calls and recovered nothing (R5);
  - loop 1.8-ea failed its preregistered harm test (R1′).
- **Token history.** Earlier work (Phase 0) had already halved the loop's tokens, from 2,037 to 973
  per query, at unchanged accuracy.

**7. What is still unresolved?**

| Gap | Evidence | Needed |
|---|---|---|
| Ambiguous questions | R6 Part B: D was unsafe on 5/5 "which component failed on the X Line" questions. Each answer named one supported incident, so neither check fires | A mechanism that detects several matching entities, then asks or enumerates |
| Incomplete enumeration without relations | R3c: 4/8 silently incomplete. R5: cc-1.0 flagged all 6 incomplete or abstained answers (0/20 false flags) but recovered none | Typed relations with provenance on every chunk. A completeness flag may be kept as a warning |
| Exact identifiers in dense retrieval | R4: 5 of D's 6 Northvale misses were IDs (e.g. AE-2026-005) that the embedding did not retrieve | An exact-identifier or keyword index next to the vectors |
| Domain-bound components | R4: B2's linker and gate-1.0's regexes were Meridian-specific. The schema port fixed the gate; relver needs title labels | Gate and verifier rules generated from the ingested schema |
| Conflicting documents | No corpus contains two contradicting documents | A preregistered test before production claims |
| Checks inside the loop | R6 replayed the checks after D. A blocked answer cannot yet trigger a new search | Measure in the product (Stage 9 onward) |
| Generality | One model, temperature 0, two synthetic corpora, hundreds of items in total | Product evaluation set and a second model (Stage 14) |

## Deviations from preregistration (all experiments)

| Experiment | Deviation | Effect |
|---|---|---|
| R2 | D1: item 2032's corrupt target changed from MP-101 to MP-121 before the run, because MP-102's text would have revealed a masked MP-101. G1 hashes `chroma.sqlite3`, since Chroma rewrites its HNSW files on open. Report fields were added after review and before freezing | none on outcome rules |
| R2′ | Amendment 1 (`9d672d4a`), committed before the freeze: D1, D2 and the V4 denominator | preregistered as an amendment |
| R3 | D1: source hashes are taken with CRLF read as LF, after `core.autocrlf` rewrote line endings in a merge. D2: three roadmap categories are covered by other cases or excluded with reasons | both before freezing |
| R1, R1′, R2′b, R4, R5, R6 | none after freezing | — |
| Stage 6 close | `.gitattributes` pins research sources and the Meridian relation schema to LF in the working copy (committed blobs unchanged). Replay comparison ignores relver's hash-order-dependent claim trace | no result or code changed |

R4's 4030 scoring artefact (role id against title), R4's P2/P8 inconsistency and R5's quota
stop are reported in their sections. None of them was corrected after the results were read.

## Threats to validity

- **Synthetic corpora.** Both corpora were generated with clean typed relations and controlled
  vocabulary. Real documents have messier structure, noisier extraction and fewer explicit
  relations. R4 tests transfer across domains but not across levels of document quality.
- **Interventions are constructed.** Masking, edge corruption and retrieval degradation are
  synthetic, and each targets one failure at a time. Real failures combine. Each intervention was
  checked to do exactly what it claims (validate phases), but its realism is assumed.
- **Small cells.** Most cases have 6–10 items, and the R6 live types have 5 each. Differences of
  one or two items are within noise. The preregistered thresholds were set with this in mind, but
  no confidence intervals are claimed.
- **One model, one provider.** All answers come from `openai/gpt-oss-120b` on Groq at temperature 0.
  Hosted inference is not bit-reproducible, so a re-run may differ on a few items. The frozen files
  are the record.
- **Author-designed corpora and questions.** The same team built the corpora, the questions and the
  systems. Preregistration and fixed decision rules limit, but do not remove, this risk.
- **Deterministic scorers.** Exact-match extraction cannot credit a correct answer phrased
  unexpectedly. R4 item 4030 is a known case. Scorer outcomes were re-checked against recorded
  answers in every validate phase.
- **Replay instead of integration.** The gate and verifier were evaluated on recorded answers, not
  inside a live loop. An integrated loop could behave differently, for example by searching again
  after a block.
- **Phase 2 prompts were rebuilt for R6**, using loop 1.7's own formatter, because Phase 2 did not
  record prompts.

## Provenance of all frozen results

Full hashes, git blob ids and the last commit for every result, cache, freeze record, dataset and
research module are in [results_manifest.json](results_manifest.json). `python
scripts/make_manifest.py --check` verifies them.

| Experiment | Preregistration (commit) | Freeze record (commit) | Frozen result (sha256 prefix) | Dataset |
|---|---|---|---|---|
| Phase 1 | — | `experiment_frozen_retrieval_config.json` (`5e82d275`) | `0e944282aa60` | v1.1 `8f61e760d6ec` |
| Phase 2 | design frozen in `experiment_architecture_freeze_b2.json` (`d2a7588f`) | — | `experiment_architecture_benchmark_…_phase2_frozen.json` `c70e8a416b12` | v1.1 `8f61e760d6ec` |
| R1 | in R1 section | `experiment_robustness_r1_freeze.json` | `experiment_robustness_r1_…_frozen.json` `941f0d4a710a` | r1-1.0 `c43c0014d43d` |
| R1′ | `4bb8ad51` | `experiment_r1prime_freeze.json` `50c7f1668dfc` | `experiment_r1prime_*` (`82f38bba`) | r1-1.0, v1.1 |
| R2 | `3f0adeba` | `experiment_robustness_r2_freeze.json` (`7a2fd592`) | `…_r2_…_frozen.json` `97d3e3af4b80` | r2-1.0 `a8c8d16943fa` |
| R2′ | `78116bc5`, amendment `9d672d4a` | `experiment_r2p_freeze.json` (`314206b7`) | `experiment_r2p_…_frozen.json` `eb633e0cdae5` | r2p-1.0 `b7962113340d`, relschema-1.0 `97176c8a7d26` |
| R2′b | `021965ee` | `experiment_r2pb_freeze.json` (`ade6df9c`) | `experiment_r2pb_…_frozen.json` `6f956b258474` | r2pb-1.0 `05b44a069d33` |
| R3 | `67879563` | `experiment_r3_freeze.json` (`9a467a07`) | `experiment_r3_…_frozen.json` `fffb0dda2ec1` | r3-1.0 `0b9faa1e4962` |
| R4 | `c90afd31` | `experiment_r4_freeze.json` (`e60f70d4`) | `experiment_r4_…_frozen.json` `2b515ffe338f` | northvale 1.0 `36be7a118b64`, relschema-northvale-1.0 `2a190ee4f9fd` |
| R5 | `2b7bf2e4` | `experiment_r5_freeze.json` (`9b4f0999`) | `experiment_r5_completeness_groq_frozen.json` `ed48089ad3d8` | R3c, v1.1, northvale |
| R6 | `2303ad78` | `experiment_r6_freeze.json` (`ce6722bf`) | `experiment_r6_live_groq_frozen.json` `a33778875044` | all of the above |

**Offline re-validation at close.** `python scripts/replay_all.py --replay` was run on 2026-12-05.

- All nine validate phases pass (R1–R6). This includes re-scoring every recorded answer and the
  regressions against earlier frozen results.
- Every replay and report phase reproduces its committed file after volatile fields are removed:
  - timestamps, the git revision and measured latencies;
  - relver's claim trace.

  The claim trace is volatile because, when a fact is witnessed in both directions (MP-117
  `maintains` PS-19, or PS-19 `maintained_by` MP-117), relver records the direction that Python's
  set order gives. `PYTHONHASHSEED` randomises that order. Decisions, final answers, entity
  verdicts and every outcome total are identical across hash seeds. The only metric affected is
  R2′'s per-relation breakdown (`by_relation`), where one claim can move between `maintains` and
  `maintained_by`. Its totals do not change.
- `python scripts/make_manifest.py --check` gives 184 files, 0 mismatches.

Two working-copy problems were found and fixed at close. Neither changed any committed content:

- `core.autocrlf` had checked the research sources and the Meridian relation schema out with
  CRLF. The R2′ and R2′b raw-byte source checks failed, although the content equalled the frozen
  content. `.gitattributes` now pins these files to LF.
- The replay phases rewrite result files that later freezes hash. `replay_all.py` therefore runs
  every validate phase first, and restores the committed copies after comparing.

**Result files stay at the repository root.** Roadmap step 6.3 allowed moving outputs into
`results/` only through a commit that updates every path reference. The paths are hashed by name
in the freeze records (`PROTECTED` tables in R2′–R6). They are cited throughout this document and
read by the runners and by `app/routers/rlm.py`. Moving them would require editing frozen
validation code, so the move was not made. `results_manifest.json` gives each file's experiment
and role instead.

---

# Phase 3 follow-up: R7 and R8 (closing the missed targets)

Phase 3 closed with five targets not met: R4 P3, P7 and P8, R6 H5 (ambiguity) and conflicting documents
(untested). The frozen results stay as they are. R7 and R8 test fixes as new, versioned components, each
preregistered before any evaluation (`PREREGISTRATION_R7.md`, `PREREGISTRATION_R8.md`).

Model: Groq `openai/gpt-oss-120b`, temperature 0, `max_tokens` 512, reasoning effort low, D's loop 1.7 bounds.
Tokens: R7 50,042 in / 5,805 out; R8 19,719 in / 2,979 out.

## New components

| Component | Fixes | Rule |
|---|---|---|
| `relver-1.1` (`rlm/relation_verifier_v11.py`, schema v1.1 per corpus) | R4 P7: 5 correct answers rejected because they named protocols and standards by title | relver-1.0 plus title aliases from the schema; aliases shared by two entities are dropped |
| `idx-1.0` (`rlm/id_retrieval.py`) | R4 P8, P3: dense retrieval missed exact ids (D searched `event_AE-2026-016 details` and got unrelated standards) | the defining chunk of an id in the query replaces the lowest-ranked result if missing; otherwise the result is unchanged |
| `idx-1.1` (`rlm/id_retrieval_v11.py`) | R7 H5 misses | idx-1.0 plus numbered references (`2026/01`) |
| `amb-1.0` (`rlm/ambiguity.py`) | R6 H5: one confident answer when several entities match | candidates = same-type entities on the answer's shortest relation path from the question's anchors, every hop text-supported; unnamed candidates turn the answer into an enumeration |
| `cf-1.1` (`rlm/conflict_v11.py`) | conflicting documents | two documents giving different values for the same attribute (unit plus a shared cue word) turn the answer into a statement of the conflict that cites both |

All run after the answer, with no model call. I+ = hybrid + idx retrieval, loop 1.7, gate, relver-1.1, amb-1.0, cf-1.1.

## Test sets

- **192 recorded rows** (Phase 2, R1–R4), replayed offline.
- **r7c-1.0** (29, held out): 15 ambiguous questions (equipment failing at two stations, a device on two wards,
  a building with four devices), 14 controls with one answer. Built by rule from the corpus graphs.
- **r7d-1.0** and **r8d-1.0** (12 each): Meridian plus 8 register documents that contradict a platform count,
  maintenance interval or held time; 4 controls each. r8d uses only facts r7d skipped and was built after R7.

## Results

**Recorded rows (192, offline):**

| | good | unsafe | false rejections vs D |
|---|---|---|---|
| D | 149 | 34 | — |
| I (R6: gate + relver-1.0) | 164 | 1 | 5 (R4 titles) |
| I11 (relver-1.1) | 169 | 1 | 0 |
| **I+** | **173** | **1** | **0** |

amb-1.0 also completed four R3 list answers that named one of two procedures (other → good). The one
remaining unsafe row is R4's known scoring artefact.

**Northvale with idx-1.0:** 6 recorded R4 rows retrieve differently; re-run, all 6 correct (4022, 4023, 4036,
4037, 4038, 4040). Answerable 32/38 → **37/38** (97.4%, P8 target 85%), two-hop + cross-document 11/16 →
**16/16** (P3). Meridian Phase 2: idx changes no retrieval, 60/60 kept.

**Ambiguity (r7c, held out):**

| | ambiguous: correct / unsafe | controls: correct / needless flag |
|---|---|---|
| D | 3 / 12 | 14 / 0 |
| **I+** | **15 / 0** | **14 / 0** |

**Conflicting documents:**

| | r7d conflicts (R7, idx-1.0) | r8d conflicts (R8, held out, idx-1.1) | r8d controls |
|---|---|---|---|
| D | 4 correct / 4 unsafe | 4 / 4 | 4 correct |
| I+ | 6 / 2 | **8 / 0** | **4 correct, 0 false flags** |

## Hypotheses

| | Hypothesis | Observed | |
|---|---|---|---|
| R7 H1 | relver-1.1: R4 false rejections ≤ 1, none elsewhere, R2 blocks kept | 0, 0, R2 unsafe 0 | **met** |
| R7 H2 | idx-1.0: Northvale ≥ 33/38, multi-hop ≥ 13/16, Meridian ≥ 59/60 | 37/38, 16/16, 60/60 | **met** |
| R7 H3 | amb-1.0 held out: unsafe ≤ 2/15 | 0/15 (D 12/15) | **met** |
| R7 H4 | amb-1.0 controls: correct ≥ 12/14, needless flags ≤ 1 | 14/14, 0 | **met** |
| R7 H5 | cf-1.1: conflicts unsafe ≤ 1/8, controls 0 false flags and ≥ 3/4 | 2/8 unsafe | **not met** |
| R7 H6 | no harm on the 192 rows | 0 false rejections, unsafe 1 = 1 | met (development data for cf-1.1, see D1) |
| R7 H7 | checks < 50 ms | 24.8 ms | **met** |
| R8 H1 | held out r8d: unsafe ≤ 1/8, controls 0 false flags and ≥ 3/4 | 0/8, 0, 4/4 | **met** |
| R8 H2 | no harm (Phase 2, Northvale, r7c) | 60/60, 37/38, 16/16; r7c 0/15 unsafe, 14/14 | **met** (idx-1.1 changed no recorded retrieval) |
| R8 H3 | checks < 50 ms | 10.3 ms | **met** |

**Why R7 H5 failed:** both misses (7410, 7411) asked about an incident by number. D retrieved the two
register entries but not the incident document, so only one value was in evidence and cf-1.1 had nothing to
compare. idx-1.0 recognises upper-case codes only. R8 added numbered references (idx-1.1) and tested on a new
held-out set.

## Deviations

- **R7 D1 (before the freeze):** the first offline replay showed cf-1.0 flagging 13 correct recorded answers
  (two attributes sharing a unit, e.g. morning and evening headways). cf-1.1 replaced it before any hosted
  run; cf-1.0's result is kept (`experiment_r7_offline_cf10.json`, condition `I11+amb+cf10`: 13 false
  rejections). The 192 rows are therefore development data for cf-1.1, and r8d is its held-out test.
- **R7 D2, D3 (after the hosted run, harness only):** the report read the live file one level too high, the
  resume loader turned string keys into integers, and amb graphs were cached by `id()` of short-lived wrappers,
  so item 7113 was checked against another corpus's graph. Fixed and re-scored from the recorded cache with no
  new model calls; the pre-fix scores are in `experiment_r7_report_d3.json` (H3 was met either way: 1/15).

## Production boundary (replaces the R6 table's last rows)

| Component | Decision | Basis |
|---|---|---|
| relver-1.1 (schema with title aliases) | **approved** | R7 H1: 0 false rejections, 24/24 R2 blocks kept |
| Exact-identifier retrieval idx-1.1 | **approved** | R7 H2, R8 H2: Northvale 37/38, no harm on Meridian |
| Ambiguity enumeration amb-1.0 | **approved** | R7 H3/H4: 0/15 unsafe, 0 needless flags |
| Conflict detection cf-1.1 | **approved with conditions**: numeric attributes only (number + unit) | R8 H1 held out 0/8 unsafe; R7 D1 shows the risk on same-unit attributes |
| Ambiguity, conflicting documents | no longer missing / untested | R7, R8 |

Wired into the API: `app/answer_checks.py` runs gate → relver-1.1 → amb-1.0 → cf-1.1 in `/rlm/ask` when
`VERIFIER_ENABLED` is true. idx-1.1 is a retrieval component and is built into the Stage 8–9 pipeline.

## Limitations

- r7c, r7d and r8d are small (29, 12, 12) and synthetic; the conflicts are numeric and planted.
- amb-1.0 needs typed relations whose hops the text supports; it cannot enumerate relations the graph lacks.
- cf-1.1 does not see textual conflicts ("is withdrawn" vs "is in service") or conflicts it did not retrieve.

## Reproduce

```bash
python experiments/build_r7_ambiguity.py
python benchmark_corpora/meridian/conflict/build_conflict.py --ingest
python experiments/closure_r7.py --phase validate
python experiments/closure_r7.py --phase offline
python experiments/closure_r7.py --phase live --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python experiments/closure_r7.py --phase report
python benchmark_corpora/meridian/conflict/build_conflict_v2.py --ingest
python experiments/closure_r8.py --phase validate
python experiments/closure_r8.py --phase live --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume
python experiments/closure_r8.py --phase report
```

With the committed caches, the live phases make no model calls.
