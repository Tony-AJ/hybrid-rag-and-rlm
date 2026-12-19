# Setup notes and troubleshooting

Problems this project actually ran into, with their fixes. Production incidents are covered
in [OPERATIONS.md](OPERATIONS.md).

## Local setup in one place

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-app.txt                  # the exact pins CI uses (Python 3.12)
cp .env.example .env                                 # LLM_PROVIDER=mock works offline
uvicorn app.main:app --port 8000                     # API; /ready turns 200 after the model loads
cd Frontend && npm ci && npm run dev                 # Gloss on http://localhost:3000
python -m pytest -q                                  # the suite (CI requires 93% coverage of app/)
```

The first start downloads the embedding model (about 90 MB) and takes about 20 s to load it.

## Using Ollama instead of Groq

```bash
ollama pull llama3.1:8b              # the default Ollama model; any chat model works
```

Set `LLM_PROVIDER=ollama`, plus `LLM_MODEL` if it isn't the default. `LLM_BASE_URL` defaults to
`http://localhost:11434/v1`. When the API runs in Docker and Ollama runs on the host, use
`LLM_BASE_URL=http://host.docker.internal:11434/v1`. On Linux, also add
`extra_hosts: ["host.docker.internal:host-gateway"]` to the backend service.

All the measured results in this repository use Groq `openai/gpt-oss-120b`. A smaller local
model will answer worse. The answer checks still block what the evidence doesn't support, so
expect more abstentions rather than more wrong answers, but measure it with
`eval/product/product_eval.py --provider ollama` before relying on it.

## Startup and readiness

| Symptom | Cause | Fix |
|---|---|---|
| `SettingsError: APP_ENV=prod requires a real LLM_PROVIDER (not mock)` | production refuses the mock model | set `LLM_PROVIDER` and its key |
| `SettingsError: ... must be ...` | a setting in `.env` is invalid; the message names it | fix that line |
| `/ready` 503, `service: not built yet` | the embedding model is still loading | wait about 20 s |
| `/ready` 503, a `*_store` not writable | a storage path points at a folder you can't write | fix `VECTOR_DB_PATH`, `KB_STORE_DIR`, `UPLOAD_DIR` |
| `database schema N is newer than this release` | the database was migrated by a newer version | run the newer version, or restore the pre-upgrade backup |
| Model download fails in a container | the image runs offline (`HF_HUB_OFFLINE=1`) and `EMBEDDING_MODEL` was changed | rebuild with `--build-arg EMBEDDING_MODEL=...` |
| Port 8000 or 3000 in use | another server | stop it, or change `--port` / `HTTP_PORT` |

## Model provider

| Symptom | Cause | Fix |
|---|---|---|
| 503 `groq rejected the credential` | the key is wrong, revoked or out of quota | check `GROQ_API_KEY`; `GET /v1/llm/health` (debug routes) shows the provider's answer |
| Answers slow, `errors.rate_limited` in metrics | per-minute token limits | lower concurrency, raise the plan, or set `LLM_FALLBACK_PROVIDER` |
| Answers stop with an input-budget message | `QUESTION_MAX_INPUT_TOKENS` was reached | raise it, or lower `RETRIEVAL_TOP_K` |

## Answers

| Symptom | Cause | Fix |
|---|---|---|
| A correct-looking answer comes back as "not enough evidence" | relation verification found no extracted relation for the claim. This is common for facts in table rows or in short "X is Y" sentences | write the fact as a sentence naming both things; or, as an owner decision, set `RELATION_VERIFY=false` (product eval: 31/40 instead of 27/40, but 2 unsafe instead of 1) |
| A two-step question ("the equipment covered by MP-101 is installed where?") abstains | multi-hop retrieval stops one hop short when the linking sentence has no typed relation | name the intermediate entity in the question, or state the relation as a sentence in the document |
| Two documents disagree and the answer picks one | the conflict check compares numbers with units, so textual conflicts ("withdrawn" vs "in service") aren't detected | upload the newer file as a new version (`replaces`), so the old one is removed |
| A question about one table cell misses | row-level retrieval: the chunk holds the whole table | phrase the question with the row's label |

## Uploads

| Symptom | Cause | Fix |
|---|---|---|
| 413 | the file is over `MAX_UPLOAD_MB` (25) | split it, or raise the limit (and nginx's `client_max_body_size`) |
| 415 | not PDF, DOCX, Markdown or plain text, or the content doesn't match the extension | convert the file |
| Job `failed` with a parse error | encrypted, damaged or scanned (image-only) PDF | decrypt it, or run OCR first |
| 200 with `duplicate: true` | the same bytes are already in the knowledge base | nothing to do |

## Windows development

| Symptom | Cause | Fix |
|---|---|---|
| Research hash checks fail after a merge | `core.autocrlf` rewrote line endings | `.gitattributes` pins hashed files to LF; re-checkout them (`git checkout -- <file>`) |
| `PermissionError` deleting a temporary Chroma folder | Chroma keeps its files open | close the client first, or delete with `ignore_errors` at the end |
| `UnicodeEncodeError` printing results | the console uses cp1252 | `set PYTHONIOENCODING=utf-8`; the eval scripts reconfigure stdout themselves |
| Account creation 422 "a password must not contain your name or email address" | the password rules | choose another password |
| Playwright script can't find `playwright` | ESM imports ignore `NODE_PATH` | the scripts use `createRequire`; install with `npm i -g playwright` and `npx playwright install chromium` |
