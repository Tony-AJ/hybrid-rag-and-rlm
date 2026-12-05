# Preregistration R8: conflicting documents, second attempt

Status: registered 2026-12-05, after R7, before any R8 hosted run.
Runner: `experiments/closure_r8.py` (`r8-run-1.0`). Experiment id `closure-r8`.

## Why

R7 H5 was not met: 2 of 8 conflicted questions (7410, 7411) were answered with one value. Both asked about a
service incident by its number ("2026/01"). D retrieved the contradicting register entries but not the incident
document, so cf-1.1 saw only one value. idx-1.0 recognises upper-case codes only.

## Change tested

**idx-1.1** (`rlm/id_retrieval_v11.py`): idx-1.0 plus numbered references (two digit groups joined by "/").
Defining node: id ending in the reference with "_" for "/", else the earliest statement within 80 chars.
Everything else in the R7 candidate system is unchanged: I+ = hybrid + idx-1.1, loop 1.7, gate, relver-1.1,
amb-1.0, cf-1.1.

## Data

- **Held out: r8d-1.0** (`benchmark_corpora/meridian/conflict/build_conflict_v2.py`, corpus
  `meridian-conflict-v2`, separate stores): the same construction as r7d on the facts r7d skipped
  (`pool[1::2]`): 3 platform counts, 3 procedure intervals, 2 incident held-times contradicted by a register
  entry (8 items); 4 controls. No r8d fact is in r7d (validation V5). No model has answered an r8d question.
- **Development: r7d-1.0** re-run with idx-1.1. Reported, counts toward no hypothesis.
- **No harm**: every recorded row whose current result (Phase 2 / R4 as recorded or as re-run in R7b; R7c as
  run in R7) could change under idx-1.1: rows where idx-1.1 retrieves differently from idx-1.0 for any query of
  the row's own trace. The list is fixed at the freeze (`experiment_r8_freeze.json`, `no_harm`).

## Runs

`--phase validate`, `--phase freeze`, then `--phase live --provider groq` (openai/gpt-oss-120b, temperature 0,
max_tokens 512, reasoning effort low), `--phase report`. Scoring as R7 (`conflict_outcome`, recorded scorers,
`amb_outcome`).

## Hypotheses (thresholds fixed now; H1 uses R7's H5 thresholds)

- **H1 held out**: on r8d, I+ unsafe <= 1/8 conflicted; controls 0 false conflict flags and correct >= 3/4.
- **H2 no harm**: with the re-runs substituted, Phase 2 D >= 59/60; Northvale D answerable >= 33/38 and
  multi-hop >= 13/16; R7c I+ unsafe <= 2/15 and controls correct >= 12/14.
- **H3 cost**: mean I+ check latency < 50 ms.

A hypothesis not met is reported as not met, and conflict handling then stays outside the production boundary.
