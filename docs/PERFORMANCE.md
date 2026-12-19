# Performance and cost (Stage 15)

How fast the product path is, what slows it down, what a question costs, and what changed in
Stage 15. Every number here is measured by a script in `scripts/` and stored in
`eval/results/`. Rerun the script to check a number. Nothing in this file is an estimate unless
it says so.

Machine for all runs: Intel 12 logical CPUs, 11.7 GB RAM, no GPU, Windows 11. Embedding model:
`sentence-transformers/all-MiniLM-L6-v2` on CPU. Chunk size 400 characters, overlap 40.

| Script | Measures | Result file |
|---|---|---|
| `scripts/perf_ingest.py` | ingestion time per step, re-ingest, memory | `eval/results/perf_ingest.json` |
| `scripts/perf_query.py` | question latency per stage (mock model), profile | `eval/results/perf_query.json` |
| `eval/product/product_eval.py` | accuracy, tokens and latency with a real model | `eval/results/product_eval_*.json` |
| `scripts/load_test.py` | concurrent users, mixed load, restart recovery | `eval/results/load_test.json` |

## Ingestion

| File | Chunks | Time | Rate | Re-ingest (unchanged) |
|---|---|---|---|---|
| 10-page PDF | 20 | 0.53 s | 19 pages/s | 0.16 s |
| 50-page PDF | 100 | 1.13 s | 44 pages/s | 0.29 s |
| 200-page PDF | 400 | 4.17 s | 48 pages/s | 0.79 s |
| 200-page DOCX | 200 | 2.06 s | 97 pages/s | 0.62 s |
| 200-page Markdown | 200 | 1.95 s | — | — |

- Embedding takes about 93% of ingestion time (3.9 s of 4.17 s for the 200-page PDF). Parsing,
  chunking, extraction, the relation check and storage together take under 0.2 s.
- Batch sizes from 32 to 256 made no difference on CPU, so the default is unchanged.
- **Change: vector reuse.** A chunk whose text is unchanged keeps its stored vector. This covers
  a re-ingest of the same document and a new version (`replaces`) of a document. Re-ingesting
  the 200-page PDF dropped from 4.17 s to 0.79 s (embedding from 3900 ms to 307 ms). Reuse is
  keyed by the SHA-256 of the chunk text. If collecting the old vectors fails, everything is
  embedded again, so the change can't serve a stale vector.
- The model loads once per process in about 20 s. Process memory is 452 MB after load, with a
  peak of 558 MB while ingesting 200 pages.

## Questions

Measured with the mock model (`perf_query.py`, 38 Ashmere questions, top_k 5), so the numbers
cover only the system's own work. The model's time is added later.

| | p50 | p95 |
|---|---|---|
| First time a question is asked | 17.4 ms | 29.5 ms |
| Repeated question (query vector cached) | 8.6 ms | 13.3 ms |
| Answer checks (gate, relver, ambiguity, conflicts) | 0.4 ms | 1.1 ms |

- **Change: collection handle cache.** Looking up the Chroma collection took 2.5 ms of a 5.3 ms
  search. The handle is now cached per knowledge base, and the cache is cleared when the
  knowledge base is dropped.
- **Change: query vector cache.** An LRU of 512 query vectors, keyed by model and text. The
  first-pass p50 went from about 22 ms to 17.4 ms.
- With a hosted model, the model dominates. With Groq `openai/gpt-oss-120b` the product eval
  measured p50 7.1 s and p95 21.8 s per question. Next to that, the system's own 17 ms doesn't
  matter.

## Models and cost

Both models ran the 40-question product eval (`docs/EVALUATION.md`) with low reasoning effort:

| | gpt-oss-120b | gpt-oss-20b |
|---|---|---|
| Correct | 27/40 | 24/40 |
| Unsafe (wrong answer let through) | 1 | 2 |
| Tokens per question (input / output) | 760 / 108 | 744 / 114 |
| Latency p50 | 7.1 s | ~7 s |

**The 120b model stays the default.** It gets 3 more questions right with one fewer unsafe
answer, for about 2× the token price.

Price per million tokens (input / output). **These prices are not verified:** Groq's pricing
page renders in JavaScript, so we couldn't read it. The figures come from third-party listings:

| | Older listing | Reported from 2026-12-01 |
|---|---|---|
| gpt-oss-120b | $0.15 / $0.60 | $0.33 / $0.71 |
| gpt-oss-20b | $0.075 / $0.30 | $0.17 / $0.36 |

Cost per 1000 questions at the measured token counts: **120b $0.18–0.33, 20b $0.09–0.17.**

- **Change: per-question budgets.** `QUESTION_MAX_INPUT_TOKENS` (default 24000) and
  `QUESTION_MAX_OUTPUT_TOKENS` (default 4000) cap the tokens one question can use across all
  its model calls. A question that hits the cap stops calling the model and abstains. At the
  prices above, the worst case per question is $0.006–0.011 for 120b and $0.003–0.0055 for 20b.
- **Change: cost on each answer.** Set `LLM_PRICE_INPUT_PER_MTOK` and
  `LLM_PRICE_OUTPUT_PER_MTOK` to your provider's current prices, and every answer's `usage`
  then carries `cost_usd`. With no price set, `cost_usd` is `null`, not a guess.

## Load

`scripts/load_test.py` starts the real server (one uvicorn process, as deployed), with auth on
and rate limits off. The mock model waits 1500 ms per call (`LLM_MOCK_LATENCY_MS`) to stand in
for a hosted model without spending tokens. Every question gets a unique suffix, so the query
cache never helps: the numbers below are the worst case. Each phase runs for 20 s.

| Users asking | Answers/s | p50 | p95 | Errors | Server CPU |
|---|---|---|---|---|---|
| 1 | 0.53 | 1.56 s | 3.09 s | 0 | 58% |
| 4 | 1.46 | 1.77 s | 6.94 s | 0 | 78% |
| 8 | 4.01 | 1.58 s | 3.07 s | 0 | 161% |
| 16 | 5.72 | 1.94 s | 4.25 s | 0 | 147% |
| 32 | 11.34 | 1.97 s | 3.81 s | 0 | 279% |
| 64 | 10.54 | 3.54 s | 6.09 s | 0 | 275% |
| 8 asking + 2 uploading | 2.32 | 1.64 s | 9.90 s | 0 | — (55 uploads) |

- Throughput rises to about 11 answers/s at 32 users, then flattens. Past that point, requests
  queue for the threadpool (about 40 threads) and latency grows instead of throughput.
- **Fix: upload route off the event loop.** The upload route was `async` but did its SQLite
  and disk work on the event loop, so each upload stalled every other request while it waited
  for the database lock. Before the fix, the mixed phase managed 0.36 answers/s and 4 uploads,
  and 64 cold users managed 1.82 answers/s. Now only reading the request body is async, and
  everything else runs in the threadpool.
- In the mixed phase, p95 stays high (9.9 s) because ingestion embedding competes with question
  embedding for the same CPUs. If uploads and questions run together at volume, run ingestion in
  a separate worker process (Stage 16).
- The metadata store is one SQLite connection behind a lock. In-process stack samples under load
  show it as the main wait after the model, but it isn't the limit at these rates.
- Memory stayed under 490 MB in all phases.

## Restart recovery

The load test queues 6 uploads, kills the server hard (no shutdown), and starts it again on the
same data. Result: the server is ready again, all 6 queued documents complete (64 documents
before, 70 after), answers return 200, and the queued text can be searched.

## Not done

- No GPU runs. A GPU would mainly speed up embedding, which is 93% of ingestion time.
- One server process only. There is no multi-worker or multi-machine test.
- Prices are unverified (see above). Check the provider's page before quoting a cost.
