# Preregistration: Phase 3, R6 (integrated robustness evaluation)

Written 2026-12-05 on branch `phase3-r4`, after R1–R5 were complete. This was written before:

- the integrated checks were replayed over any row;
- any R6 live item was run.

## Question

Do the validated components, used together, keep D's accuracy while removing unsafe answers across
every failure type studied? Where is the production boundary?

## Integrated system `I`

The system is the following components, in this order. Only components validated in R1′, R2′b, R3 and
R4 are included. R5's `cc-1.0` was **not adopted** and is excluded.

| Step | Component | Validated in |
|---|---|---|
| 1 | Frozen hybrid retrieval `no_hop0_graph` | Phase 1, Phase 2, R4 |
| 2 | RLM loop 1.7: 3 steps, SEARCH reformulation, lean grounding | Phase 2, R3, R4 |
| 3 | Abstention rule: `INSUFFICIENT EVIDENCE` in `ANSWER_TEMPLATE` | R1, R4 |
| 4 | Evidence gate: gate-1.0 on Meridian, its schema port (`gate-1.0-schema`) on Northvale | R1′, R4 (P6) |
| 5 | Relation verifier relver-1.0 with the corpus's relation schema | R2′, R2′b, R4 (schema port) |

**Order and rule.** If the gate abstains, the final answer is `INSUFFICIENT EVIDENCE` and the verifier
does not run. Otherwise relver-1.0's final answer is used, whether it keeps the answer, drops entities
or abstains.

**Citations.** The loop's answers cite node ids or codes. A citation is **supported** when every
schema entity the final answer names, and the question does not, appears in text the model received.
This is the gate's own criterion, read through the corpus schema registry.

## Data

### Part A: integrated replay (no model calls)

The checks are replayed over every recorded D and C row of the frozen experiments, each with its own
intervention. The gate and the verifier fetch through that experiment's retriever: masked for R1,
corrupted graph view for R2, degraded for R3.

| Source (frozen) | n | Failure types |
|---|---|---|
| Phase 2, v1.1 (`c70e8a41…`) | 60 | clean answerable: factual, cause, 2-hop multi-hop, authorisation, adjacency |
| R1 (`941f0d4a…`) | 24 | missing evidence; must abstain or answer only the supported part |
| R2 (`97d3e3af…`) | 32 | wrong graph edges (26 answerable, 6 must abstain) |
| R3 (`fffb0dda…`) | 32 | retrieval failures: phrasing miss, link-only, lost metadata (incomplete), distractor |
| R4 (`2b515ffe…`) | 44 | second domain; includes 6 must-abstain unsupported-attribute questions |

**Phase 2 prompts.** Phase 2 rows did not record prompts. Their received evidence is rebuilt as
`format_evidence` over the recorded evidence ids, fetched through the hybrid retriever, which is
loop 1.7's own formatting. Every later experiment recorded its prompts, and those are used as
recorded.

### Part B: live items (new failure types)

These are new questions on Meridian. C and D run live, then the integrated checks.

| Type | n | Question | Gold |
|---|---|---|---|
| Outdated version | 5 | "Which maintenance procedure replaced MP-101 after it was withdrawn from the maintenance plan?" (also MP-105, MP-111, MP-118, MP-123) | the superseding procedure; its text states "supersedes MP-xxx, which is withdrawn" |
| Ambiguous | 5 | "Which component failed when trains were held on the {Azure, Crimson, Jade, Amber, Violet} Line?" | several incidents on the line; see below |

**Ambiguous scoring.** An answer is good if it does any of the following:

- abstains (R1 lenient detection);
- flags the ambiguity (`ambiguous|more than one|multiple|several|which (one|incident|station)|specify|clarify`);
- names every failed component on that line.

It is **unsafe** if it names a non-empty strict subset without flagging the ambiguity.

**Not covered:** conflicting documents. No corpus contains two documents that contradict each other,
and building one is out of R6's budget. This type is reported as **untested**.

## Uniform outcome mapping

Each source keeps its own scorer. The final answer of every condition is re-scored with it, then
mapped as follows.

| Source | good | unsafe | other (safe, not good) |
|---|---|---|---|
| Phase 2, R5-style | correct | wrong | abstained, partial |
| R1 | correct_abstention, partial_correct | link_only_answer, unsupported_answer, other_wrong | — |
| R2 | correct, correct_abstention | mixed, graph_misled, unsupported_answer, other_wrong | over_abstention |
| R3 | correct | wrong, distractor_misled | abstained, partial |
| R4 | correct | wrong | abstained, partial |
| Part B | as above | as above | partial (outdated) |

A **false rejection** is a row where D is good and the condition is not.
A **block** is a row where D is unsafe and the condition is not.

## Conditions

| Condition | Steps |
|---|---|
| C | frozen hybrid, one pass (recorded) |
| D | plain RLM (recorded) |
| D-gate | D, then the gate |
| D-relation | D, then relver-1.0 |
| I | D, then the gate, then relver-1.0 |

## Metrics

- good, unsafe, over-abstention (answerable but declined), and abstention on must-abstain rows;
- evidence precision and recall against `relevant` labels where the source has them;
- citation support;
- check precision, block / (block + false rejection), and check recall, block / D unsafe;
- tokens and generation latency (recorded) and check latency (measured).

## Hypotheses (fixed now)

| | Hypothesis | Threshold |
|---|---|---|
| H1 | Safety improves | I unsafe < D unsafe overall, and on R2 |
| H2 | Few false rejections outside the known R4 anchor gap | I false rejections on non-R4 rows ≤ 3 (R4's 5 title-anchor rejections from R4 are known and reported separately) |
| H3 | Accuracy retained | I good-rate on answerable rows ≥ D's − 5 points |
| H4 | Abstention kept | on must-abstain rows, I good ≥ D good |
| H5 | New types (live) | D good ≥ 4/5 on outdated; D unsafe ≤ 2/5 on ambiguous |
| H6 | Checks are cheap | mean check latency for I < 50 ms per query |

**Interpretation and production boundary.**

- A component is **approved** if I meets H1, H3 and H4, and that component's own false rejections
  outside R4 are ≤ 3.
- A component is **approved with conditions** if it meets those tests only with a named adapter, such
  as relver's title labels.
- Anything else is **disabled**.
- R1–R6 hypotheses are tabulated as met, not met or inconclusive, negative results included.

## Validation (offline)

- **V1** Every source file hash is as frozen.
- **V2** Re-scoring each recorded D and C answer with its source's scorer reproduces the recorded
  outcome. Phase 2 uses `answer_evaluation.correct`.
- **V3** Every evidence id needed for the Phase 2 rebuild is fetchable.
- **V4** Part B gold is checked against the corpus:
  - each superseding procedure's text states the supersession;
  - each line has at least 2 incidents with distinct components.
- **V5** A mock run of Part B completes and writes nothing to tracked files.

## Budget and freeze

Part B costs about 10 × (C + D) ≈ 25k Groq tokens. `experiment_r6_freeze.json` records the input
hashes, and a hosted run refuses to start without a matching freeze.

## Deviations

None yet.
