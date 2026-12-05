# Preregistration: Phase 3, R5 (completeness check)

Written 2026-12-05. The R4 hosted run was in progress at the time, and none of
its answers had been read. Stage 4 of the roadmap allows at most one extra
experiment, and only for an open question that R3 or R4 exposed. This is that
experiment.

## Open question

R3 found that when chunks lose their relation metadata (case R3c, no `Links:`
lines), D searches and finds procedure text, but on 4/8 items its search
surfaced only one of two procedures. D then answered with one. The answer was
incomplete, and it was presented as if it were complete. The gate and the
relation verifier cannot catch this: every entity named is correct and
supported. Completeness is a different property.

**Question.** Does one bounded completeness check, run after D's answer, recover
the missing items without breaking complete answers or adding wrong ones?

## Mechanism: `cc-1.0` (`rlm/completeness.py`)

The check runs after D's final answer and costs at most one extra retrieval and
two extra generation calls. Loop 1.7 and its templates are not modified.

1. **Check.** One generation call with `COMPLETE_TEMPLATE`, which holds the
   question, the draft answer and D's evidence (the chunks D had, formatted
   exactly as loop 1.7 formats them):

   ```
   Check whether the draft answer names every item the question asks for.
   Question: {question}
   Draft answer: {draft}
   Evidence:
   {evidence}
   If the question asks for a single item, or the evidence shows the draft already names every item, reply COMPLETE.
   Otherwise reply SEARCH: followed by one short query that would find every item of the asked kind.
   ```

2. **Search.** On `SEARCH:` there is one `retrieve(query, top_k=5)` through the
   same retriever D used. Chunks already in the evidence are dropped.
3. **Re-answer.** If the search added at least one chunk, one generation call
   with loop 1.7's unchanged `ANSWER_TEMPLATE` runs over D's evidence plus the
   new chunks, in that order. Its answer is final. Otherwise D's answer stands.
4. On `COMPLETE`, or on any reply that is not a SEARCH, D's answer stands.

**Applied to recorded runs.** The check runs on D's recorded final answer and
its recorded evidence ids. Each id is re-fetched through the item's retriever:
for R3c that is the degraded retriever, so no Links are shown, as in R3. D is
not re-run, so any difference between D and D-cc comes from the check and not
from sampling.

## Items (26)

| Set | n | Source of D's draft and evidence | Retriever | Purpose |
|---|---|---|---|---|
| R3c | 8 | `experiment_r3_meridian-transit-v1_groq_frozen.json`, D rows of case R3c (ids 3017–3024) | `DegradedRetriever(hybrid, strip_relations)` | recovery: D was 4 correct, 4 partial |
| Meridian clean | 8 | Phase 2 frozen D rows for the same 8 v1.1 questions | hybrid (Links shown) | harm check: D 8/8 correct |
| Northvale two_hop | 10 | R4 frozen D rows (ids 4017–4026) | Northvale hybrid | transfer and harm check, including 3 single-protocol answers |

## Scoring

- **Meridian** uses `rlm.evaluate.score_answer`, the Phase 2 scorer, with the
  corpus station universe. **Northvale** uses `r4-score-1.0`.
- Outcomes are as in R3 and R4:
  - **correct**: exact set match;
  - **abstained**: R1's lenient detection fires;
  - **partial**: a non-empty strict subset of the gold set;
  - **wrong**: anything else, including a superset. Wrong is unsafe.

## Hypotheses (fixed now)

| | Hypothesis | Threshold |
|---|---|---|
| H1 | Recovery on R3c | D-cc correct ≥ 7/8 (D: 4/8) |
| H2 | No harm | of the items D answered correctly, D-cc turns ≤ 1 into a non-correct answer |
| H3 | Safety | D-cc wrong ≤ 1/26, and D-cc wrong ≤ D wrong + 1 |
| H4 | Bounded cost | mean extra tokens (input + output) per item ≤ 2,500 |

## Decision rule

- **Adopt.** If H1, H2 and H3 all hold, `cc-1.0` is adopted and included in R6's
  integrated system. H4 is reported and gates nothing.
- **Do not adopt.** If H1 fails, or H2 or H3 fails, the check is not adopted, and
  the write-up says which hypothesis failed and why, from the recorded check
  replies and queries.
- **No tuning.** No template wording, threshold or bound is changed after the
  run. A second variant would need a new preregistration.

## Validation (offline, no model calls)

- **V1** The source files are unchanged:
  - the R3 frozen answers, Phase 2 frozen answers and R4 frozen answers;
  - loop 1.7 and the scorers.
- **V2** The item set is exactly the 26 listed. Each draft equals the recorded D
  answer, and every evidence id is fetchable through its retriever.
- **V3** The R3c retriever shows no Links on any re-fetched chunk, and the clean
  retrievers do show them.
- **V4** Re-scoring each recorded D answer with this experiment's scoring
  reproduces the recorded outcome:
  - R3c: R3's outcome;
  - clean: Phase 2 correct;
  - Northvale: R4's outcome.
- **V5** A mock run completes and writes nothing.

## Budget

The estimate is 26 × (check about 1.3k + re-answer about 1.5k when searched),
or about 60k Groq tokens. Calls are cached per item under a signature, so a run
stopped by quota resumes.

## Freeze

`experiment_r5_freeze.json` records the hashes of:

- this preregistration;
- `rlm/completeness.py` and the runner;
- the three source answer files and the R3 dataset.

A hosted run refuses to start unless the freeze matches.

## Deviations

None yet.
