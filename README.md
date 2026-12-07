# rag-service

[![CI](https://github.com/ncodesbit/rag-service/actions/workflows/ci.yml/badge.svg)](https://github.com/ncodesbit/rag-service/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A self-hostable retrieval-augmented generation service. Upload documents into collections,
search them with hybrid keyword and vector retrieval, and ask questions that Claude answers
from your documents, with citations that point back to the exact chunks used. The service runs
on PostgreSQL with pgvector and nothing else is required.

## What it does

- **Ingests** text, Markdown, PDF and HTML through a durable job queue built on Postgres
  (`FOR UPDATE SKIP LOCKED`, leases with heartbeats, retries with backoff and jitter), so an
  upload is never lost between the API and the worker.
- **Chunks by structure:** Markdown and HTML are split at headings and each chunk keeps its
  heading path (`Install > Docker`). Paragraphs are packed to about 1000 characters with a
  150-character overlap.
- **Embeds locally** with FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX on CPU), with no
  embedding API to pay for or wait on.
- **Searches** in keyword (Postgres full text), vector (pgvector HNSW) or hybrid mode, fusing
  the two rankings with reciprocal rank fusion.
- **Answers with citations:** retrieved chunks go to Claude as `search_result` blocks, so the
  citations are native API citations that map back to chunk IDs, not markers parsed out of
  the text.
- **Streams** answers over Server-Sent Events (sources, text deltas, citations, then a
  terminal event), with keep-alive pings. Disconnecting the client cancels the model request.
- **Runs without an LLM** too: an extractive mode returns the best passages, which suits
  offline use, tests and the eval.
- **Operates cleanly:** API keys, request IDs in structured JSON logs, a Redis rate limiter,
  upload limits, a single error envelope, liveness and readiness probes, graceful worker
  shutdown.

## Architecture

```mermaid
flowchart LR
    client([Client]) -->|HTTP + SSE| api[api<br/>FastAPI]
    api -->|SQL| pg[(PostgreSQL 17<br/>pgvector)]
    api -.->|rate limit| redis[(Redis<br/>optional)]
    api -->|search_result blocks,<br/>streamed| claude[Claude API]
    pg -->|LISTEN/NOTIFY + polling| worker[worker<br/>extract, chunk, embed]
    worker -->|claim, heartbeat,<br/>write chunks| pg
```

One image, two processes. The **api** stores an upload and enqueues its ingestion job in the
same transaction, then returns `202`. The **worker** claims the job, extracts and chunks the
text, embeds the chunks, and swaps them in atomically. Search and ask run entirely in the api.
[docs/architecture.md](docs/architecture.md) has the ingestion sequence, the job state
machine and the reasoning behind each piece. [docs/api.md](docs/api.md) is the HTTP contract.

## Quick start

Requires Docker with Compose.

```bash
cp .env.example .env          # optional: add ANTHROPIC_API_KEY to get answers from Claude
make up                       # postgres, redis, migrations, api on :8000, worker
```

Without an Anthropic API key, start it in extractive mode instead:
`ANSWER_PROVIDER=extractive make up`. On first start the api and worker download the
embedding model (about 65 MB) into a shared volume, so the first upload can take a moment
longer.

```bash
BASE=http://localhost:8000

# 1. Create a collection
COLLECTION=$(curl -s -X POST "$BASE/v1/collections" \
  -H 'Content-Type: application/json' -d '{"name": "rag-service docs"}' | jq -r .id)

# 2. Upload documents (202 Accepted: ingestion runs in the worker)
for f in README.md docs/architecture.md docs/api.md; do
  curl -s -X POST "$BASE/v1/collections/$COLLECTION/documents" -F "file=@$f" | jq -r .job.id
done

# 3. Check the documents are ready
curl -s "$BASE/v1/collections/$COLLECTION/documents" | jq '.items[] | {filename, status, chunk_count}'

# 4. Search (hybrid by default; "vector" and "keyword" are also available)
curl -s -X POST "$BASE/v1/collections/$COLLECTION/search" \
  -H 'Content-Type: application/json' \
  -d '{"query": "what happens when a worker crashes mid-job?", "k": 3}' \
  | jq '.results[] | {filename, heading, score, vector_rank, keyword_rank}'

# 5. Ask, and watch the answer stream in with its citations
curl -N -X POST "$BASE/v1/collections/$COLLECTION/ask" \
  -H 'Content-Type: application/json' \
  -d '{"question": "What happens when a worker crashes mid-job?", "stream": true}'
```

Drop `"stream": true` to get the whole answer as one JSON object. Interactive OpenAPI docs are
at http://localhost:8000/docs. `make smoke` runs the same upload, search and ask sequence as a
check (CI runs it against the compose stack on every push). `make down` stops the stack and
keeps the data volumes.

## Local development

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Postgres with pgvector can come from
the compose file.

```bash
make install                          # .venv from uv.lock, including dev tools
cp .env.example .env
docker compose up -d postgres redis   # or point DATABASE_URL at your own Postgres + pgvector
make migrate
make dev                              # API with reload on :8000
make worker                           # in a second terminal
```

For Claude answers, authenticate the Anthropic SDK on your machine:

```bash
ant auth login   # or set ANTHROPIC_API_KEY
```

Inside Docker, set `ANTHROPIC_API_KEY` in your shell or in `.env`, and compose passes it
through. `make help` lists every target.

## Configuration

All settings are environment variables (a `.env` file is read too). [.env.example](.env.example)
lists every one. The ones you are most likely to change:

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://rag:rag@localhost:5432/rag` | Postgres with the `vector` extension available |
| `REDIS_URL` | unset | Enables rate limiting on search and ask |
| `API_KEYS` | unset | Comma-separated keys. When set, `/v1` requires `X-API-Key` |
| `CORS_ORIGINS` | unset | Comma-separated browser origins |
| `MAX_UPLOAD_BYTES` | `20971520` | Upload size limit (20 MiB) |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per key (or per IP without auth) |
| `ANSWER_PROVIDER` | `anthropic` | `anthropic` or `extractive` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Model for answers |
| `ANSWER_EFFORT` | `medium` | `low`, `medium`, `high`, `xhigh` or `max` |
| `ANSWER_MAX_TOKENS` | `16000` | Output cap per answer |
| `EMBEDDER` | `fastembed` | `fastembed`, or `hashing` (deterministic, for tests only) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any 384-dimension FastEmbed model |
| `EMBEDDING_CACHE_DIR` | FastEmbed default | Where the model is cached (`/app/models` in the image) |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Characters |
| `RETRIEVAL_CANDIDATES` | `50` | Hits taken from each list before hybrid fusion |
| `RRF_K` | `60` | Reciprocal rank fusion constant |
| `HNSW_EF_SEARCH` | `100` | pgvector HNSW search breadth |
| `WORKER_CONCURRENCY` | `4` | Jobs per worker process |
| `JOB_MAX_ATTEMPTS` | `5` | Attempts before a job is failed |
| `JOB_LEASE_SECONDS` / `JOB_HEARTBEAT_SECONDS` | `60` / `15` | Lease length and renewal interval |
| `LOG_LEVEL` / `LOG_FORMAT` | `INFO` / `json` | `console` for readable local logs |

Settings are validated at startup. For example, an overlap of half the chunk size or more, or a
heartbeat no shorter than the lease, fails before anything runs.

## Design decisions

- **Postgres is the queue.** The upload and its job commit in one transaction, so there is no
  window where a document exists without work scheduled for it, and there is no broker to run.
  `SKIP LOCKED` claims, leases fenced by worker ID, heartbeats and a reaper give at-least-once
  delivery that survives crashed workers. The handler replaces a document's chunks in one
  transaction, so a duplicate run is harmless. A dedicated broker becomes worth its cost well
  beyond the job rates document ingestion produces.
- **Hybrid retrieval with RRF.** Keyword search catches exact identifiers and rare terms that
  small embedding models blur, and vector search catches paraphrases. Reciprocal rank fusion
  combines them by rank, which avoids normalising keyword scores against cosine similarity, and
  each hit reports its rank in both lists so ranking can be debugged.
- **IDF-weighted keyword ranking, chosen by measurement.** Keyword search matches any of the
  question's terms and scores a chunk by the BM25 inverse document frequency of the terms it
  contains. The first version used Postgres' `ts_rank_cd`, which weighs every term equally;
  on SciFact that dragged hybrid search below vector-only search. Five ranking variants and
  three fusion weightings were compared before choosing this one (see Evaluation).
- **Native citations instead of prompt conventions.** Sending chunks as `search_result` blocks
  makes Claude return structured citations that index into the request. The API maps them to
  chunk IDs directly, with nothing parsed out of the text and no invented sources.
- **One event protocol for every provider.** Claude and the extractive fallback both yield
  block, delta, citation and done events. SSE and JSON responses are two encodings of the same
  stream, and the API layer never branches on the provider.
- **Local embeddings.** A 384-dimension ONNX model runs on CPU in a worker thread. That makes
  ingestion free, offline and deterministic, at some quality cost compared with large hosted
  embedding models. The dimension is fixed in the schema on purpose.
- **Short database checkouts.** `/ask` gives its connection back to the pool after retrieval,
  before generation, so slow answers cannot exhaust the pool.
- **Fail open where it is safe.** If Redis is down, rate limiting is skipped rather than
  failing requests, and `/readyz` reports Redis as failing so the outage is still visible.
- **Typed, layered, testable.** Routers are thin, services own transactions, and a composition
  root wires everything, so tests inject fakes without monkeypatching. mypy runs in strict
  mode.

## Testing

```bash
make lint typecheck   # ruff (lint + format check), mypy --strict
make test             # unit tests: no services, no network
make test-integration # needs Postgres + pgvector, e.g. docker compose up -d postgres
```

Unit tests cover chunking, extraction, fusion, backoff, metrics, settings validation, the
Claude stream translation (SDK event objects fed through a fake client), SSE framing
and keep-alive, rate limiting (fakeredis), and the API's error envelope, auth, request IDs and
upload limits.

Integration tests create a throwaway database per run, apply the Alembic migration, and check
that it matches the models, round-trips upgrade and downgrade, and supports the full flow:
upload, worker ingestion, search in every mode, and ask over JSON and SSE (with a fake Claude
client). The queue tests cover the failure paths: retries with backoff ending in failure,
concurrent claimers never sharing a job, expired leases being reclaimed and fenced, the reaper,
heartbeats keeping long jobs alive, lost leases cancelling the handler, and shutdown handing
unfinished jobs back. No test calls a paid API.

## Retrieval evaluation

`make eval` measures retrieval quality on [BEIR SciFact](https://github.com/beir-cellar/beir):
5,183 scientific abstracts and 300 test claims with expert relevance judgements. The script
downloads the dataset into `evals/.cache/` (not committed) and ingests every abstract through
the real upload, queue and worker path. It runs each claim in keyword, vector and hybrid mode,
maps chunks back to abstracts, and reports Recall@5, Recall@10, MRR@10 and nDCG@10 plus search
latency. Results are written as JSON to `evals/results/`.

```bash
docker compose up -d postgres   # or any migrated Postgres + pgvector in DATABASE_URL
make eval                       # options: make eval ARGS="--limit-queries 50 --max-docs 1000"
```

Results from one full run (all 5,183 abstracts, 300 test claims) at commit `18fcc66`, on an
Apple-silicon Mac with PostgreSQL 16.2, pgvector 0.6.2 and `BAAI/bge-small-en-v1.5` embeddings
(10,099 chunks):

| Mode    | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |
|---------|----------|-----------|--------|---------|--------|--------|
| hybrid  | 0.792    | 0.861     | 0.692  | 0.727   | 15.3   | 22.5   |
| vector  | 0.769    | 0.855     | 0.684  | 0.723   | 9.0    | 12.7   |
| keyword | 0.709    | 0.775     | 0.626  | 0.656   | 6.1    | 10.3   |

Latency is the search call alone (query embedding included), measured in-process on one
laptop after the tables are analyzed and each mode has run 20 untimed queries: useful for
comparing modes, not as a capacity figure. The full report is in
[`evals/results/`](evals/results/).

**What the evaluation changed.** The first version ranked keyword matches with Postgres'
`ts_rank_cd`, and on this benchmark that made hybrid search *worse* than vector search alone
(nDCG@10 0.647 against 0.723). `ts_rank_cd` weighs every query term equally, so the common
words in a question filled the keyword list with weak matches, and fusion let them push good
vector hits down. [`evals/compare_keyword_rankers.py`](evals/compare_keyword_rankers.py)
compared five keyword rankers on the same ingested corpus, each on its own and fused with the
vector results:

| Keyword ranker (matching any query term unless noted) | Keyword nDCG@10 | Hybrid nDCG@10 |
|---|---|---|
| `ts_rank_cd` (first version) | 0.434 | 0.647 |
| `ts_rank_cd`, every term required | 0.062 | 0.726 |
| `ts_rank` | 0.592 | 0.699 |
| `ts_rank`, length-normalised | 0.591 | 0.694 |
| Sum of matched terms' BM25 IDF (adopted) | 0.656 | 0.727 |

Requiring every term scores well in hybrid only because the keyword list is nearly always
empty, which turns hybrid into vector search. IDF weighting is the one option that makes
keyword search useful on its own and keeps hybrid at least level with vector. Down-weighting
the keyword list in fusion (weights 0.5 and 0.3) raised hybrid nDCG@10 by 0.003 and 0.007.
Those weights would be fitted to the same 300 test claims they are scored on, so fusion stays
unweighted. Both tables come from the same ingest of the corpus.

**What measuring latency caught.** Hybrid latency swung between 17 and 65 ms at the median
from one full run to the next. Analyzing the tables before timing made hybrid consistently
slow, and keyword search with it. With fresh statistics, Postgres planned the join between
query terms and chunks as a scan of every chunk against every term instead of one GIN index
lookup per term, which cost 56 ms instead of 6 ms at the median. The keyword query now fetches
each term's posting list in a subquery the planner cannot flatten, and returns the same
results on all 300 claims.

On SciFact, hybrid ends up level with vector search, with slightly higher recall at 10. Its
queries are paraphrased scientific claims, which is where embeddings are strongest. The case
for hybrid is queries built around exact strings such as error codes, identifiers or product
names, which embeddings tend to blur; this dataset does not test that.

To reproduce the comparison, keep a collection and run the script:

```bash
uv run python evals/run_retrieval_eval.py --keep --modes vector
uv run python evals/compare_keyword_rankers.py
```

Dataset: SciFact, Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020,
as distributed by BEIR (Thakur et al., NeurIPS 2021 Datasets and Benchmarks). It is licensed
CC BY-NC 2.0: fine for evaluation, not for commercial redistribution. This repository does not
include the data.

## Project layout

```
.
├── src/rag_service/
│   ├── api/            # app factory, routers, middleware, deps, SSE, rate limiting
│   ├── core/           # settings, logging, database engine, error types
│   ├── db/             # SQLAlchemy models
│   ├── evaluation/     # ranking metrics
│   ├── generation/     # Claude and extractive answer generators
│   ├── ingestion/      # format detection, extraction, chunking, pipeline
│   ├── jobs/           # Postgres job queue, backoff, handlers, worker loop
│   ├── retrieval/      # embedders, keyword/vector/hybrid search, RRF
│   ├── schemas/        # request and response models
│   ├── services/       # collections, documents, answers
│   └── worker.py       # worker entry point
├── migrations/         # Alembic (async) and the initial schema
├── tests/
│   ├── unit/
│   └── integration/    # real Postgres + pgvector
├── evals/              # BEIR SciFact retrieval eval; results/ holds JSON reports
├── docs/               # api.md (HTTP contract), architecture.md
├── scripts/smoke.sh    # end-to-end check against a running stack
├── Dockerfile          # multi-stage, non-root runtime
├── docker-compose.yml  # postgres, redis, migrate, api, worker
└── Makefile
```

## Limitations

- One embedding model per deployment. Switching to a model with a different dimension needs a
  migration and re-ingesting every document.
- Keyword ranking uses BM25's IDF but not its term-frequency or length components, and
  document frequencies are counted per query rather than kept in a statistics table, which
  gets slower as a collection grows into millions of chunks. Text is processed with the
  English configuration, so other languages get stemming that does not fit them.
- PDFs need a text layer. Scanned PDFs fail ingestion with "no extractable text", since there
  is no OCR.
- Uploaded files are stored in Postgres, which suits documents measured in megabytes. Large
  corpora of big files would want object storage.
- API keys are global: there are no per-collection permissions or tenants.
- The rate limiter uses fixed one-minute windows, so a client can burst up to twice the limit
  across a window boundary.
- `/ask` is single-turn. There is no conversation history.
- On pgvector older than 0.8, a vector search in a small collection inside a large table can
  return fewer than `k` results, because the collection filter runs after the index scan.
  Version 0.8 and later (including the compose image) use iterative scans and are not affected.
- The eval measures retrieval only, not answer quality.

## License

[MIT](LICENSE)
