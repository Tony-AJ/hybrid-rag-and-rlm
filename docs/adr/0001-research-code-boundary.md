# ADR-0001: Research code is frozen and imported read-only

Status: accepted, 2026-12-05

## Context

Phase 3 froze the RLM loop, the scorers, the evidence gate, the relation verifier
and the benchmark harness. Freeze records hash their bytes, and the published
results depend on them (`results_manifest.json`, tag `phase3-final`). The product
needs the same loop and checks.

## Decision

- `rlm/`, `experiments/`, `benchmark.py` and `benchmark_corpora/` are not edited
  for product work. The product imports them read-only, through adapters in `app/`.
- When the product needs different behaviour, it gets a new module or a new
  version (for example `relver-1.1` with schema-generated labels). That module is
  validated against the frozen results with `scripts/replay_all.py` before it is
  used.
- `app/service.py`'s `hybrid_search` scoring is the frozen retrieval formula. Any
  change to it is a research change, not a refactor.
- Lint and formatting exclude the frozen paths.

## Consequences

- Phase 3 stays reproducible from any later commit: CI runs the manifest check.
- Some duplication stays (the benchmark service construction, for example) until
  adapters replace it.
