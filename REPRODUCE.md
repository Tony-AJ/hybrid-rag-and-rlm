# Reproducing Phase 1–3

This file explains how to check, replay and re-run every research result in
[RLM_EXPERIMENTS.md](RLM_EXPERIMENTS.md) using only this repository. The release tag is
`phase3-final`.

There are three levels. Each one costs more than the one before.

| Level | What it shows | Model calls | Time |
|---|---|---|---|
| 1. Verify | Every result file is byte-identical to what the write-ups cite | none | seconds |
| 2. Replay | Datasets, scorers and checks reproduce the recorded outcomes; deterministic checks are re-applied to recorded answers | none | minutes |
| 3. Re-run | New model answers are generated from the frozen inputs | Groq | hours; about 0.8M tokens across all experiments |

Levels 1 and 2 are exact. Level 3 is not bit-exact, because hosted models are not guaranteed to
return identical text at temperature 0. A re-run should be compared with the frozen result, and
must not replace it.

## Setup

Requirements: Python 3.10–3.12 (the runs used 3.12.10 on Windows 11) and git.

```powershell
git clone -c core.autocrlf=true <repo> hybrid-rag-and-rlm
cd hybrid-rag-and-rlm
git checkout phase3-final
python -m venv .venv
.venv\Scripts\activate             # POSIX: source .venv/bin/activate
pip install -r requirements-research.txt
```

[requirements-research.txt](requirements-research.txt) pins the exact versions the experiments
used. The application's full dependency set is in `pyproject.toml` and `poetry.lock`.

**Line endings: clone with `core.autocrlf=true` on every OS.** Every committed blob is stored
with LF. The research machine checked files out with `core.autocrlf=true`. Some cited hashes, and
the raw-byte checks in the R1–R3 validate phases, are of that checkout. Examples are the Meridian
`dataset.json` (`8f61e760…`) and the Phase 2 frozen result (`c70e8a41…`). `.gitattributes` pins
the files that were frozen in LF form to LF on any setting:

- `rlm/*.py`, `experiments/*.py` and `benchmark.py`;
- the Meridian relation schema;
- the R4–R6 inputs and results.

With any other setting, the content is the same, but some raw hashes differ. For that reason the
manifest records both `sha256` and `lf_sha256`, and the verify step reports a file whose content
differs only in line endings as `EOL-ONLY`, not as a change.

**Vector stores.** The Chroma stores under `db/` are rebuilt from the tracked corpora. The
embedding model is `sentence-transformers/all-MiniLM-L6-v2`; the first run downloads it.

```powershell
python ingest_data.py                              # Meridian store (see README.md)
python benchmark_corpora/northvale/ingest.py       # Northvale store (R4–R6)
```

Each runner's validate phase compares the store's corpus fingerprint with the frozen value and
fails if they differ.

## Level 1: verify the results

```powershell
python scripts/make_manifest.py --check
```

[results_manifest.json](results_manifest.json) lists every result, cache, freeze record,
preregistration, dataset and research module. For each file it records the experiment, its role,
its hashes, its git blob id and the commit that last changed it. The check writes nothing. Run
`python scripts/make_manifest.py` without `--check` only when deliberately rebuilding the manifest.

## Level 2: offline replay

```powershell
python -m pytest tests -q --ignore=tests/test_api_compliance.py
python scripts/replay_all.py                       # validate phase of every experiment
python scripts/replay_all.py --replay              # also re-apply the deterministic checks
```

`replay_all.py` runs each runner's `--phase validate`: source hashes, dataset rules, retriever
interventions, re-scoring of recorded answers, and mock runs. With `--replay` it also runs the
`replay` and `report` phases, which re-apply the gate, relver and the R6 integrated system to the
recorded answers. Afterwards it runs the manifest check.

The replay phases rewrite their replay and report files. Their outcome fields are deterministic.
The measured check latencies (`*_latency_ms`) vary from machine to machine, so those files can
differ in that field only. Use `git diff --stat` to see what changed, and `git checkout -- <file>`
to restore the committed copy.

`tests/test_api_compliance.py` fails on `main` before Phase 3 and is unrelated to the research code.

## Level 3: re-run with a model

Put a Groq key in `.env`:

```
GROQ_API_KEY=...
```

All runs used `openai/gpt-oss-120b` at temperature 0, `max_tokens` 512 and reasoning effort low.
The free tier allows 200k tokens a day. Every runner caches each call under a signature, so a run
stopped by the quota continues with `--resume`.

A hosted run refuses to start unless the experiment's freeze record matches its inputs. Write the
new answers to a scratch copy, and never edit a `*_frozen.json` file.

| Experiment | Preregistration | Commands |
|---|---|---|
| Phase 0, token optimisation | in RLM_EXPERIMENTS.md | `python -m rlm.evaluate --provider groq --model openai/gpt-oss-120b --corpus meridian-transit-v1 --grounding lean --reasoning-effort low --resume` |
| Phase 1, fusion ablation | — | `python -m experiments.fusion_ablation` then `python -m experiments.freeze_retrieval_config` (no model) |
| Phase 2, five architectures | — | `python -m experiments.architecture_benchmark --provider groq --model openai/gpt-oss-120b --reasoning-effort low --resume` |
| R1, missing evidence | in RLM_EXPERIMENTS.md | `python -m experiments.robustness_r1 --phase answers <model flags> --resume` |
| R1′, evidence gate | `PREREGISTRATION_R1_PRIME.md` | `robustness_r1_prime --phase replay`, then `--phase answers --variant ea --dataset r1 <model flags> --resume`, then `--phase report` |
| R2, wrong edges | `PREREGISTRATION_R2.md` | `robustness_r2 --phase answers <model flags> --resume`, then `--phase replay-gate`, then `--phase report` |
| R2′, relation verifier | `PREREGISTRATION_R2_PRIME.md` + amendment 1 | `robustness_r2_prime --phase answers <model flags> --resume`, then `--phase replay`, then `--phase report` |
| R2′b, readable contradictions | `PREREGISTRATION_R2_PRIME_B.md` | `robustness_r2_prime_b --phase answers <model flags> --resume`, then `--phase replay`, then `--phase report` |
| R3, retrieval failures | `PREREGISTRATION_R3.md` | `robustness_r3 --phase answers <model flags> --resume`, then `--phase replay`, then `--phase report` |
| R4, second domain | `PREREGISTRATION_R4.md` | `python benchmark_corpora/northvale/generate_corpus.py` (deterministic, seed 20261205), ingest, then `robustness_r4 --phase answers <model flags> --resume`, then `--phase replay`, then `--phase report` |
| R5, completeness check | `PREREGISTRATION_R5.md` | `completeness_r5 --phase run <model flags> --resume`, then `--phase report` |
| R6, integrated | `PREREGISTRATION_R6.md` | `integrated_r6 --phase replay`, then `--phase live <model flags> --resume`, then `--phase report` |

Here `<model flags>` stands for
`--provider groq --model openai/gpt-oss-120b --reasoning-effort low`, and every runner is invoked
as `python -m experiments.<name>`.

## Where results live

The experiment outputs stay in the repository root, at the paths every runner, freeze record,
write-up and the app's `/rlm` router use. Moving them would change paths that the freeze records
hash and that the write-ups cite. [results_manifest.json](results_manifest.json) is the index, and
gives each file's experiment and role.

| Role | Pattern | Meaning |
|---|---|---|
| frozen_result | `*_frozen.json`, `experiment_frozen_retrieval_config.json` | the read-only result each write-up cites |
| freeze_record | `*_freeze*.json` | input hashes taken before a hosted run |
| cache | `*_cache_*.json` | per-call model cache that `--resume` uses |
| result | other `experiment_*.json`, `exp_*.json`, `benchmark_*.json` | retrieval metrics, replays, reports and comparisons |
| preregistration | `PREREGISTRATION_*.md` | hypotheses and rules, committed before each run |
| dataset | `benchmark_corpora/**` | corpora, query sets, robustness datasets and relation schemas |
| source | `experiments/*.py`, `rlm/*.py` | runners, scorers and checks |
