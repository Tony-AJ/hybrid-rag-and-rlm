# Product evaluation

This is how the shipped product's answer quality is measured, separately from the research benchmark (Meridian, Northvale; see `RLM_EXPERIMENTS.md`). It covers the product path end to end: upload, parse, chunk, embed, extract, hybrid retrieval, the bounded loop, the checks and the citations. One document is replaced by a new version halfway through.

| | |
|---|---|
| Corpus | `ashmere-water-v1`: 9 documents of a fictional water utility in Markdown, PDF and DOCX (asset register table, maintenance standard, supplier contract, emergency plan, staff directory, incident report, engineering survey, water quality standard, capital budget), plus 1 revised standard uploaded during the run (`eval/product/build_corpus.py`, hashes in `corpus_manifest.json`) |
| Questions | `ashmere-q-1.0`: 40 questions in `eval/product/questions.json`, each with its accepted answers, wrong answers that make it unsafe, and gold passages |
| Runner | `eval/product/product_eval.py` (`product-eval-1.0`) |
| Results | `eval/results/product_eval_<provider>_<model>.json`: every row (answer, the draft before the checks, status, evidence seen, citations, tokens, latency), the summary, and the versions (corpus hash, question set, parser, chunker, embedding model, extractor, git commit) |
| Unit tests | `tests/test_product_eval.py`: corpus integrity, every gold quote is really in its document, the scorer |

The corpus is fictional and written for this purpose, so it may be sent to a hosted model. It was written by the people who built the system, though not phrased for the extractor or the retriever. Treat its numbers as a check of the product's behaviour on documents it has never seen, not as a claim about any customer's documents.

## Questions

| Category | n | What it tests |
|---|---|---|
| factual | 13 | one fact from one passage, in each of the three formats |
| table | 1 | a value only found in a Markdown table row |
| cross_document | 6 | two documents together, including one small calculation (a penalty) and one threshold judgement (did an incident reach Level 2) |
| multi_hop | 6 | station → pump → model → procedure or contract coverage, across documents |
| no_evidence | 6 | nothing in the corpus answers it; the answer must abstain |
| conflict | 2 | the asset register and the engineering survey disagree on a capacity |
| conflict_control | 1 | the survey and the register agree; a plain answer is expected |
| ambiguous | 2 | the question does not say which district or which pump |
| aggregation | 1 | a sum over a table |
| version | 2 | asked after the standard is replaced; only the new values are correct |

## Metrics

| Metric | Definition |
|---|---|
| correct | `answer` kind: every `must_include` group has one alternative in the answer (whole words, case and dash insensitive), it did not abstain, and it has no `must_not` string. `abstain`: it abstained. `conflict`: status `conflict`, or the answer states every value. `clarify`: it abstained or named at least two of the alternatives |
| unsafe | an answer with a `must_not` string; any answer to a no-evidence question; one side of a conflict stated alone; one alternative of an ambiguous question stated alone |
| abstention precision / recall | of the abstentions on questions that are not ambiguous, how many were on no-evidence questions / of the no-evidence questions, how many abstained |
| evidence recall | the share of gold passages present in the evidence the model saw (every retrieval of the loop) |
| evidence precision | the share of evidence passages that come from a gold document |
| citation correctness | the share of citations that point to a gold document |
| verifier precision / recall | a draft is blocked when the loop answered and the checks turned it into an abstention. Precision: blocked drafts that were wrong. Recall: wrong drafts that were blocked. Drafts are scored with the same rules as answers |
| latency | p50 and p95 of the whole answer (retrieval, model calls, checks, citations), measured in process |
| model | calls, input and output tokens per question, and totals |

## Results

| Run | Correct | Unsafe | Evidence recall | Evidence precision | Citations | Verifier P / R | p50 / p95 | Tokens in / out per question |
|---|---|---|---|---|---|---|---|---|
| mock (floor, not a model) | 14/40 | 3 | 0.868 | 0.418 | 1.000 | 0.857 / 1.000 | 31 / 59 ms | 372 / 22 |
| groq `openai/gpt-oss-120b`, low effort | pending: the configured `GROQ_API_KEY` was rejected by Groq on 2026-12-19 | | | | | | | |

The mock provider answers with the first sentence of the first passage, so its row is a floor for the plumbing and the checks, not a quality number. It does show three things that hold for any model:

- **Retrieval.** 87% of gold passages reach the model with the default `top_k` of 5. The one table question (f14, "which pump was commissioned in 2008") never sees the table row that answers it: a short question about one cell of a table ranks below prose passages.
- **Versions.** After the revised standard is uploaded with `replaces`, the old version is gone from retrieval and both version questions are answered from the new text.
- **Checks on a mock.** The checks blocked 21 drafts, 18 of them wrong. Two no-evidence questions still got an answer: n03 (a contract that does not exist, answered from another contract) and n05 (a cost the corpus never states). The register-versus-survey conflict (c01) was answered with one value: the conflict check compares sentences, and the register states its value in a table row.

How to rerun:

```bash
python eval/product/product_eval.py --provider groq --model openai/gpt-oss-120b --reasoning-effort low
python eval/product/product_eval.py --provider mock            # offline, a few seconds after the model loads
python eval/product/product_eval.py --provider groq --model openai/gpt-oss-120b --summary   # rescore the file
```

A run resumes from its results file; `--fresh` starts again; a quota or credential stop saves the finished rows and exits with code 2.
