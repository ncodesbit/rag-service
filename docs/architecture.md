# Architecture

rag-service is two processes built from one image, with PostgreSQL as the only stateful
dependency:

- **api** (FastAPI on uvicorn) accepts uploads, answers search and ask requests, and streams
  answers over Server-Sent Events. It never parses or embeds documents.
- **worker** (`python -m rag_service.worker`) claims ingestion jobs from Postgres, then extracts,
  chunks and embeds documents.

Postgres holds everything: collections, uploaded bytes, chunks with their embeddings and
full-text vectors, and the job queue. Redis is optional and only backs the API rate limiter.

```mermaid
flowchart LR
    client([Client]) -->|HTTP + SSE| api[api]
    api -->|SQL| pg[(PostgreSQL + pgvector)]
    api -.->|rate limit| redis[(Redis, optional)]
    api -->|search_result blocks| claude[Claude API]
    pg -->|LISTEN/NOTIFY| worker[worker]
    worker -->|claim, heartbeat, chunks| pg
```

## Source layout

| Package | Responsibility |
|---|---|
| `core` | Settings, logging, engine/session factories, typed application errors |
| `db` | SQLAlchemy models (the Alembic migration is the schema of record) |
| `ingestion` | Format detection, text extraction, chunking, the ingest pipeline |
| `jobs` | Queue operations, backoff policy, handlers, the worker loop |
| `retrieval` | Embedders, keyword/vector/hybrid search, reciprocal rank fusion |
| `generation` | Answer generators (Claude, extractive) behind one event protocol |
| `services` | Use cases the routers call: collections, documents, answers |
| `api` | App factory, routers, middleware, dependencies, SSE encoding, rate limiting |
| `evaluation` | Ranking metrics used by `evals/run_retrieval_eval.py` |

Routers stay thin: they validate input, call a service, and shape the response. Services own
transactions. The API's long-lived objects (engine, embedder, answer generator, Redis client)
are built once in `api/container.py` and injected through FastAPI dependencies, which is also
how tests swap in fakes.

## Ingestion

An upload is accepted only after it is durably queued. The document row, its bytes and the
ingestion job are written in one transaction, and the `NOTIFY` that wakes workers is sent in
that same transaction, so Postgres delivers it only on commit.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as api
    participant P as PostgreSQL
    participant W as worker

    C->>A: POST /v1/collections/{id}/documents (multipart)
    A->>A: check type, size, SHA-256 duplicate
    A->>P: BEGIN; insert document, content, job; NOTIFY rag_jobs; COMMIT
    A-->>C: 202 {document: pending, job: queued}
    P-->>W: notification (or the next poll)
    W->>P: claim: UPDATE ... FOR UPDATE SKIP LOCKED (lease, attempts + 1)
    W->>P: document -> processing, load bytes
    W->>W: extract text, chunk (thread pool)
    W->>W: embed chunks in batches (FastEmbed, thread pool)
    loop every JOB_HEARTBEAT_SECONDS while working
        W->>P: extend lease (only if still the lease holder)
    end
    W->>P: BEGIN; delete old chunks; insert chunks; document -> ready; COMMIT
    W->>P: job -> succeeded (only if still the lease holder)
    C->>A: GET /v1/jobs/{id}
    A-->>C: {status: succeeded}
```

The handler is idempotent: it replaces all of a document's chunks in a single transaction, so
running a job twice (after a lost lease, say) leaves the same result as running it once.

### Chunking

Markdown is split into sections at ATX headings (fenced code is never mistaken for a heading),
and each chunk records its heading path, such as `Deployment > Cache`. Within a section,
paragraphs are packed up to `CHUNK_SIZE` characters (default 1000). Consecutive chunks of a
section share an overlap of about `CHUNK_OVERLAP` characters (default 150), trimmed to a word
boundary. A paragraph that is too long on its own is split at sentence boundaries, then at
words, and only as a last resort at a fixed width. PDF and HTML text goes through the same
packing; HTML headings become Markdown headings first, so they produce heading paths too.

The heading path is prepended to the text that gets embedded, and it is part of the full-text
vector, so a chunk can be found by the section it belongs to.

## Job queue

The queue is the `jobs` table. A worker claims the oldest due job with one statement:

```sql
UPDATE jobs SET status = 'running', attempts = attempts + 1,
                locked_by = :worker, locked_until = now() + :lease
WHERE id = (SELECT id FROM jobs
            WHERE (status = 'queued' AND run_after <= now())
               OR (status = 'running' AND locked_until < now() AND attempts < max_attempts)
            ORDER BY run_after, created_at
            FOR UPDATE SKIP LOCKED LIMIT 1)
RETURNING ...
```

`SKIP LOCKED` lets any number of workers claim concurrently without blocking each other or
taking the same job. Partial indexes cover the two ways a row becomes claimable.

```mermaid
stateDiagram-v2
    [*] --> queued: enqueue (upload)
    queued --> running: claim (attempts + 1, lease taken)
    running --> succeeded: handler finished
    running --> queued: error, attempts left (retry after backoff)
    running --> queued: worker shutting down (released, attempt refunded)
    running --> running: lease expired, attempts left (another worker reclaims)
    running --> failed: permanent error (unreadable file)
    running --> failed: error on the last attempt
    running --> failed: lease expired on the last attempt (reaper)
    succeeded --> [*]
    failed --> [*]
```

The document's status follows its job: `pending` while queued, `processing` while a worker
works on it, then `ready` or `failed` with the error message. A scheduled retry puts it back to
`pending`.

What makes it safe:

- **Leases, not locks.** A claimed job carries `locked_by` and `locked_until`. Nothing is held
  open while the handler runs, so a crashed worker cannot wedge the queue: its lease expires
  and another worker reclaims the job.
- **Fencing.** Heartbeat, complete, fail and release all include `locked_by = <this worker>`.
  A worker that stalled past its lease cannot overwrite the result of the worker that took over.
  If a heartbeat finds the lease gone, the worker cancels its handler.
- **One clock.** Every timestamp comparison uses the database's `now()`, so clock skew between
  worker hosts does not matter.
- **Backoff with jitter.** Retry delays double from `JOB_BACKOFF_BASE_SECONDS` up to
  `JOB_BACKOFF_MAX_SECONDS`, and half of each delay is random, so jobs that failed together
  (a dependency outage) do not retry in lockstep.
- **Permanent errors fail fast.** An unreadable or encrypted PDF fails on the first attempt
  instead of burning through retries.
- **Reaping.** A job whose final attempt's lease expired would never be claimed again, so each
  worker loop marks such jobs (and their documents) failed.
- **Wake-ups.** Workers `LISTEN` on a channel and also poll every
  `WORKER_POLL_INTERVAL_SECONDS`, so a dropped listener connection or a lost notification only
  adds latency. The listener reconnects on its own.
- **Graceful shutdown.** On SIGTERM the worker stops claiming, waits up to
  `WORKER_SHUTDOWN_TIMEOUT_SECONDS` for in-flight jobs, then cancels the rest and hands them
  back to the queue without consuming an attempt.

Delivery is at least once. Exactly-once processing is not attempted. Idempotent handlers make
duplicates harmless instead.

## Retrieval

Search always runs inside one collection.

- **Keyword:** the question goes through `to_tsvector('english', ...)`, so its terms are
  stemmed and stop words are dropped exactly as they are for the stored, GIN-indexed `tsvector`
  column. A chunk matches if it contains any term (a natural-language question rarely has
  every one of its words in one chunk), and its score is the sum of the BM25 inverse document
  frequency of the terms it contains, computed over the collection at query time. Rare terms
  count for much more than common ones. Postgres' own `ts_rank` and `ts_rank_cd` weigh every
  term equally, which let common words dominate: on SciFact, IDF weighting lifted keyword
  nDCG@10 from 0.43 to 0.66 (see the README's evaluation section). Term frequency and chunk
  length are left out; the chunker already bounds chunk length. Each term is matched as an
  exact lexeme, so user text is never parsed as tsquery syntax. The query works like an
  inverted index: one GIN index scan per term fetches its posting list, whose length is the
  term's document frequency, and scores come from unnesting the lists. That scan sits in a
  LATERAL aggregate because a plain join on `tsv @@ term` was planned, once statistics were
  fresh, as every chunk against every term: nine times slower on SciFact.
- **Vector:** the question is embedded with the same model as the chunks (through
  FastEmbed's query path) and matched by cosine distance on an HNSW index (`m = 16`, `ef_construction = 64`, `hnsw.ef_search` set per query from
  `HNSW_EF_SEARCH`). On pgvector 0.8 and later, iterative index scans are switched on so the
  collection filter cannot leave a query short of results. Older versions reject that setting,
  so support is detected once at runtime.
- **Hybrid** (default): both lists are retrieved (`RETRIEVAL_CANDIDATES` each, default 50) and
  merged with reciprocal rank fusion:

  ```
  score(chunk) = sum over lists containing it of 1 / (RRF_K + rank)     RRF_K = 60
  ```

  RRF only looks at ranks, so the incompatible scales of IDF sums and cosine similarity never
  have to be normalised against each other. Every hit reports its rank in each list
  (`vector_rank`, `keyword_rank`), which makes ranking decisions easy to inspect.

## Answer generation

`/ask` retrieves first, releases its database connection, and then generates. Generation can
take many seconds, and holding a pooled connection for that long would cap concurrent answers
at the pool size.

Both answer providers emit the same events (`block start`, `text delta`, `citation`, `done`).
The non-streaming endpoint collects them. The streaming endpoint encodes them as SSE.

**Claude** (`ANSWER_PROVIDER=anthropic`). Each retrieved chunk is sent as a `search_result`
content block with citations enabled, followed by the question. Claude's answer streams back
as text blocks, and each cited span arrives as a citation whose `search_result_index` is the
position of the chunk in our request, which is the position in `sources`. Citations therefore
map to chunk IDs exactly, with no citation markers in the prompt and nothing to parse out of the
text. The request uses the beta Messages streaming API with:

- `output_config.effort` from `ANSWER_EFFORT` and `max_tokens` from `ANSWER_MAX_TOKENS`;
- server-side fallback (`fallbacks="default"`), so if the requested model cannot serve the
  request, the API may answer with a fallback model. The stream announces the switch and the
  `done` event reports the model that actually answered.

SDK errors are mapped to one `llm_unavailable` error. Missing or rejected credentials get a
message saying how to fix them. Only metadata (status, request ID) is logged, never prompt text.

**Extractive** (`ANSWER_PROVIDER=extractive`). This provider makes no model call: it returns the
top three passages as blocks, each citing its own source. It needs no credentials and is what
the tests and the eval use.

When retrieval returns nothing, neither provider is called and the answer is a fixed "couldn't
find anything" message.

### Streaming

The SSE stream sends `sources` first, then block, delta and citation events as they arrive,
and always ends with `done` or `error`. A failure after the stream has started cannot change
the HTTP status, so it is reported as the terminal `error` event, carrying the same `code`
values as the JSON error envelope. While the model is thinking and nothing is being sent, a
`: ping` comment goes out every `SSE_PING_INTERVAL_SECONDS` so proxies keep the connection
open. When the client disconnects, the response task is cancelled and the cancellation
propagates into the SDK stream, which closes the upstream request instead of letting it run to
completion unread.

## Request handling

Middleware runs outermost first:

1. **Request context:** takes `X-Request-ID` from the client (if it is a sane value) or
   generates one, binds it to the structlog context so every log line of the request carries
   it, echoes it on the response, logs one `request.completed` line with status and duration,
   and turns any unhandled exception into a 500 `internal_error` envelope.
2. **Body size limit:** rejects bodies over `MAX_UPLOAD_BYTES` (plus multipart overhead) with
   413, from `Content-Length` when present and otherwise while the body streams in, so an
   oversized upload is never buffered in full.
3. **CORS**, when `CORS_ORIGINS` is set.

Authentication is a dependency on the `/v1` router: when `API_KEYS` is set, `X-API-Key` must
match one of them (compared in constant time). Only a short hash of the key is logged. Rate
limiting is a dependency on the search and ask routes: a fixed one-minute window per API key
(or per client IP without auth) in Redis. It fails open, so a Redis outage degrades protection
rather than availability.

All errors, whether raised by services, by validation, or by the framework, leave through
handlers that produce the same `{"error": {"code", "message", "details"}}` envelope.

## Data model

| Table | Notes |
|---|---|
| `collections` | Unique `name`. Deleting one cascades to everything below. |
| `documents` | Metadata and status. Unique `(collection_id, sha256)` rejects duplicate uploads. |
| `document_contents` | Uploaded bytes, one row per document, kept apart so listing documents never reads them. |
| `chunks` | `text`, `heading`, `ordinal`, `embedding vector(384)` (HNSW, cosine), generated `tsv` (GIN). Carries `collection_id` so search filters without a join. |
| `jobs` | Kind, status, attempts, lease columns, `run_after`, `last_error`. Partial indexes for due jobs and expired leases. |

The schema is created by Alembic (`migrations/versions/0001_initial_schema.py`). The
integration suite checks that the models and the migration agree, and CI runs `alembic check`
against a migrated database.
