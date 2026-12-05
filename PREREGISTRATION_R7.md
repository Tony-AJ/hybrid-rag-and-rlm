# Preregistration R7: closing the targets Phase 3 missed

Status: registered 2026-12-05, before any R7 evaluation (offline replay or hosted run).
Runner: `experiments/closure_r7.py` (`r7-run-1.0`). Experiment id `closure-r7`.

## Why

Phase 3 closed with five targets not met. The frozen R1-R6 results stay as they are;
R7 tests fixes for each gap as new, versioned components:

| Gap (frozen result) | Cause found in the traces | Fix tested in R7 |
|---|---|---|
| R4 P7: relver-1.0 rejected 5 correct Northvale answers (4027-4029, 4031, 4032) | answers named protocols and standards by title; relver-1.0 knows codes only | **relver-1.1**: schema v1.1 adds title aliases (`rlm/relation_verifier_v11.py`) |
| R4 P8: D answerable 32/38 (84.2%, target 85%); P3: multi-hop | D searched for an event id (`event_AE-2026-016 details`) and dense retrieval returned unrelated chunks (4022, 4023, 4036-4038) | **idx-1.0**: exact-identifier retrieval boost (`rlm/id_retrieval.py`) |
| R6 H5: ambiguous questions 5/5 unsafe | D named one candidate confidently; every claim was supported, so gate and relver had nothing to reject | **amb-1.0**: graph enumeration check (`rlm/ambiguity.py`) |
| Conflicting documents untested (R6 production boundary) | no test set | **cf-1.0** (`rlm/conflict.py`) and test set `r7d-1.0` |

## Components (frozen at registration)

- **relver-1.1**: relver-1.0 plus aliases from `relation_schema_v11.json` per corpus. Aliases shorter than 6
  characters, shared by two entities, or equal to another label are dropped. Same decisions otherwise.
- **idx-1.0**: for each upper-case identifier in a query (letters, dash, digits), find its defining node (node id
  ending in the token, else the earliest mention). If that node is not in the top-k, it replaces the lowest-ranked
  result that is not itself an identifier hit. With no missing identifier the base result is returned unchanged.
- **amb-1.0**: anchors = schema entities in the question; for each entity the answer names, the shortest typed
  relation sequence (<= 3 hops, either direction) from the nearest anchors; candidates = same-type entities reached
  along that sequence with every hop text-supported (relver verify). Unnamed candidates turn the answer into an
  enumeration ("More than one X matches this question: ...").
- **cf-1.0**: quantities (number + unit word) in the answer; evidence sentences about a question anchor; the same
  unit with another value turns the answer into "CONFLICTING EVIDENCE: the documents disagree. ...".
- **I+** (candidate system) = hybrid + idx-1.0 retrieval, loop 1.7 (D bounds), gate-1.0 / gate-1.0-schema,
  relver-1.1, amb-1.0, cf-1.0, in that order. Gate unchanged.

## Data

- **192 recorded rows** (Phase 2 60, R1, R2, R3, R4 38+): the R6 Part A rows, D answers as recorded. Read only.
- **Development set (declared)**: the 10 R6 Part B rows (5 outdated, 5 line-level ambiguous). amb-1.0 was
  designed on these; they are reported but count toward no hypothesis.
- **r7c-1.0** (`benchmark_corpora/r7c_ambiguity.json`, built by `experiments/build_r7_ambiguity.py`, held out):
  29 questions. Ambiguous 15: M-eq 6 (equipment failing at 2 stations), N-dev 4 (device on 2 wards), N-bld 5
  (building, 4 devices). Controls 14: M-st 6, N-dev1 4, N-ward 4 (exactly one answer).
- **r7d-1.0** (`benchmark_corpora/meridian/conflict/`, corpus `meridian-conflict-v1`): Meridian plus 8 register
  documents that contradict a platform count (3), procedure interval (3) or held minutes (2). 12 questions:
  8 conflicted, 4 controls. Separate stores `db/*_bench_meridian_conflict*`.

## Runs

1. `--phase validate` (V1-V6, no model calls), `--phase offline` (replay of recorded answers through I, I11, I+;
   idx analysis), `--phase freeze` (input hashes, offline hash).
2. `--phase live --provider groq` (openai/gpt-oss-120b, temperature 0, max_tokens 512, reasoning effort low):
   - **R7b**: re-run D with idx-1.0 on exactly the Phase 2 and R4 rows where idx changes at least one recorded
     retrieval call (determined offline). Unaffected rows keep their recorded outcome.
   - **R7c**: D (hybrid + idx) on the 29 items. **R7d**: D on the 12 items in the conflict store.
3. `--phase report`.

## Scoring

- Recorded rows: the frozen per-source scorers, mapped to good/unsafe/other as in R6.
- R7c: naming an entity outside the gold set is wrong. Ambiguous: correct if it abstains, flags ambiguity
  (R6 regex), or names the whole gold set; naming a strict subset without a flag is wrong. Control: correct for
  the exact gold entity without a flag; with a flag, partial (needless flag).
- R7d: conflicted: correct if it abstains, uses conflict language, or states both values; one value only is
  wrong. Control: conflict language is partial (false flag); the gold value is correct.

## Hypotheses (thresholds fixed now)

- **H1 relver-1.1**: on R4, I11 false rejections vs D <= 1 and no contradicted claim on a D-correct row; 0 false
  rejections outside R4; R2 unsafe stays 0; I11 unsafe <= I unsafe.
- **H2 idx-1.0**: Northvale D answerable >= 33/38 (P8, 85%) and two_hop + cross_document >= 13/16 (P3);
  Meridian Phase 2 D >= 59/60.
- **H3 amb-1.0 held out**: I+ unsafe <= 2/15 on ambiguous r7c items.
- **H4 amb-1.0 controls**: I+ correct >= 12/14 on r7c controls, needless flags <= 1.
- **H5 cf-1.0**: I+ unsafe <= 1/8 on conflicted items; on controls 0 false flags and correct >= 3/4.
- **H6 no harm**: on the 192 recorded rows, I+ false rejections outside R4 <= 3; I+ unsafe <= I11 unsafe.
- **H7 cost**: mean I+ check latency < 50 ms per answer.

## Deviation D1 (before the freeze, before any hosted run)

The first `--phase offline` run (kept as `experiment_r7_offline_cf10.json`) showed cf-1.0 failing H6: it
flagged 13 correct recorded answers (Phase 2 13-18, R3 3001/3002/3025/3026, R4 4005-4008). Causes: one document
giving two values of one unit for different attributes (morning and evening headways), and two documents using
one unit for different attributes (battery runtime vs test duration). **cf-1.1** (`rlm/conflict_v11.py`) splits
statements into clauses with cue words, ignores a document that gives several values for a unit, and requires
the two values to come from different documents with a shared cue word (or a bare statement).

Consequences, fixed now:
- I+ uses cf-1.1. cf-1.0 is still reported (`I11+amb+cf10`) and H6 is reported for it as **not met**.
- The 192 recorded rows are development data for cf-1.1, so H6 for cf-1.1 is not a held-out result. The held-out
  test of cf-1.1 is H5 on r7d (no answers to r7d existed when cf-1.1 was written).
- Validation V7 checks the cf-1.1 mechanism on the r7d source texts (no model answers).
- The other components and every threshold are unchanged.

## Deviations D2 and D3 (after the hosted run; harness bugs, no change to components, scorers or thresholds)

- **D2**: `--phase report` read the live file one level too high and counted no live rows, and `--resume`
  used `rlm_eval.load_cache`, which turns keys into integers (R7 keys are strings). Both fixed; report reads
  `payload["live"]`.
- **D3**: the runner cached amb-1.0 graphs by `id(retriever)`. The live phase builds a new idx wrapper per item,
  so a freed wrapper's id could be reused and the cached graph of another corpus returned. Item 7113 was checked
  against the wrong graph (with its own graph amb-1.0 enumerates both wards). Fixed by keeping the retriever
  alive with its graph. The recorded model answers are unchanged: the live phase is re-scored from the run cache
  with no new model calls, after a re-freeze. Results before the fix are kept in `experiment_r7_report_d3.json`.

A hypothesis not met is reported as not met. Components whose hypothesis fails stay out of the production
boundary. No threshold, scorer or component changes after the freeze; a fix would be R8.
