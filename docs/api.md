# rag-service HTTP API contract (v1)

Shared between `rag-service` (FastAPI backend) and `rag-web` (Next.js frontend).
All JSON uses snake_case. Timestamps are ISO-8601 UTC strings. IDs are UUIDv4 strings.

## Conventions

- Base path: `/v1` (health endpoints are unversioned).
- Auth: if the server has `API_KEYS` set (comma-separated), every `/v1` request must send `X-API-Key: <key>`; otherwise 401. If `API_KEYS` is empty, auth is disabled.
- Request ID: server accepts an incoming `X-Request-ID` or generates one; always echoes it in the `X-Request-ID` response header.
- Errors (all non-2xx except 204) use one shape:

```json
{ "error": { "code": "not_found", "message": "Collection not found", "details": null } }
```

  Codes used: `validation_error` (422), `unauthorized` (401), `not_found` (404), `duplicate_document` (409, `details: {"document_id": "..."}`), `unsupported_media_type` (415), `payload_too_large` (413), `rate_limited` (429, plus `Retry-After` header in seconds), `llm_unavailable` (502), `internal_error` (500).

## Types

```ts
type Collection = {
  id: string; name: string; description: string | null;
  document_count: number; chunk_count: number;
  created_at: string; updated_at: string;
};

type DocumentStatus = "pending" | "processing" | "ready" | "failed";
type Document = {
  id: string; collection_id: string; filename: string; content_type: string;
  size_bytes: number; sha256: string; status: DocumentStatus; error: string | null;
  chunk_count: number; created_at: string; updated_at: string;
};

type JobStatus = "queued" | "running" | "succeeded" | "failed";
type Job = {
  id: string; kind: "ingest_document"; status: JobStatus;
  attempts: number; max_attempts: number; last_error: string | null;
  document_id: string | null; run_after: string; created_at: string; updated_at: string;
};

type SearchMode = "hybrid" | "vector" | "keyword";
type SearchHit = {
  chunk_id: string; document_id: string; filename: string;
  ordinal: number;            // chunk position within its document, 0-based
  heading: string | null;     // heading path for the chunk, e.g. "Install > Docker"
  text: string;
  score: number;              // mode-specific: RRF score (hybrid), cosine similarity (vector), sum of matched terms' IDF (keyword)
  vector_rank: number | null; // 1-based rank in the vector list, null if absent
  keyword_rank: number | null;// 1-based rank in the keyword list, null if absent
};

type Citation = {
  source_index: number;       // 0-based index into `sources`
  chunk_id: string; document_id: string; filename: string;
  cited_text: string;
};

type AnswerBlock = { text: string; citations: Citation[] };
```

## Endpoints

### Health
- `GET /healthz` → `200 {"status":"ok"}` (process is up)
- `GET /readyz` → `200 {"status":"ok","checks":{"database":"ok","redis":"ok"|"disabled"}}` or `503` with the same shape and a failing check value `"error"`.

### Collections
- `POST /v1/collections` body `{ "name": string (1..100, unique), "description"?: string (<=500) }` → `201 Collection`. Duplicate name → `409` code `duplicate_collection`.
- `GET /v1/collections` → `200 { "items": Collection[] }` (newest first)
- `GET /v1/collections/{collection_id}` → `200 Collection`
- `DELETE /v1/collections/{collection_id}` → `204` (cascades documents, chunks, jobs)

### Documents
- `POST /v1/collections/{collection_id}/documents` — `multipart/form-data` with field `file`.
  Accepted: `.txt`, `.md`, `.markdown`, `.pdf`, `.html`, `.htm` (by extension and/or content type). Max size `MAX_UPLOAD_BYTES` (default 20 MiB).
  → `202 { "document": Document, "job": Job }`. Same SHA-256 already in this collection → `409 duplicate_document`.
- `GET /v1/collections/{collection_id}/documents` → `200 { "items": Document[] }` (newest first)
- `GET /v1/documents/{document_id}` → `200 Document`
- `DELETE /v1/documents/{document_id}` → `204`

### Jobs
- `GET /v1/jobs/{job_id}` → `200 Job`

### Search
- `POST /v1/collections/{collection_id}/search`
  body `{ "query": string (1..2000), "k"?: int (1..50, default 8), "mode"?: SearchMode (default "hybrid") }`
  → `200 { "query": string, "mode": SearchMode, "results": SearchHit[], "took_ms": number }`

### Ask (answer with citations)
- `POST /v1/collections/{collection_id}/ask`
  body `{ "question": string (1..2000), "k"?: int (1..20, default 6), "mode"?: SearchMode (default "hybrid"), "stream"?: boolean (default false) }`

  Non-streaming → `200`:
  ```json
  {
    "answer": "full answer text (blocks joined)",
    "blocks": [ { "text": "...", "citations": [Citation] } ],
    "sources": [SearchHit],
    "provider": "anthropic" | "extractive",
    "model": "claude-opus-5-5" | null,
    "stop_reason": "end_turn" | "refusal" | "max_tokens" | null
  }
  ```

  Streaming (`"stream": true`) → `200` `Content-Type: text/event-stream`. Events, in order:
  1. `event: sources` `data: {"sources": SearchHit[]}` — exactly once, first.
  2. Zero or more, interleaved:
     - `event: block_start` `data: {"index": number}` — a new answer block begins (blocks are 0-based, sequential).
     - `event: delta` `data: {"index": number, "text": string}` — text appended to block `index`.
     - `event: citation` `data: {"index": number, "citation": Citation}` — a citation attached to block `index`.
  3. Exactly one terminal event:
     - `event: done` `data: {"provider": ..., "model": ..., "stop_reason": ..., "usage": {"input_tokens": n, "output_tokens": n} | null}`
     - or `event: error` `data: {"code": string, "message": string}`

  Each SSE message is `event: <name>\ndata: <single-line JSON>\n\n`. The server sends a `: ping` comment line every 15 s while idle.

  If retrieval returns no hits, the server answers (without calling the LLM) with a single block
  `"I couldn't find anything relevant to that in this collection."`, no citations, `provider` as configured, `stop_reason: null`.

  `provider: "extractive"` (offline mode, no LLM): one block per top source (up to 3), each block's text is the source passage and carries one citation to it.

## Implementation notes

Details of this implementation that the contract above leaves open. None of them change the wire
format.

- `duplicate_collection` (409) is returned for a duplicate collection name, as specified under
  Collections, although it is missing from the "Codes used" list.
- Errors raised by the framework itself use the same envelope: an unknown route is `not_found`
  (404) and a wrong method is `method_not_allowed` (405).
- The streaming response's header is `Content-Type: text/event-stream; charset=utf-8`, with
  `Cache-Control: no-cache` and `X-Accel-Buffering: no` so proxies do not buffer the stream.
- An `/ask` request is validated and retrieval runs before the stream starts, so a missing
  collection or a bad body is an ordinary JSON error, not an SSE `error` event. Failures after
  `sources` has been sent (for example `llm_unavailable`) arrive as the terminal `error` event.
- When retrieval finds nothing, no model is called: `model` and `usage` are `null`.
- `answer` joins blocks exactly: Claude's blocks are consecutive pieces of one answer and are
  concatenated as is; extractive blocks are separate passages and are joined with a blank line.
- `usage.input_tokens` includes prompt-cache reads and writes.
- With `"mode": "keyword"`, a question matches chunks that share any of its terms (stop words
  excluded); chunks matching more terms, closer together, rank higher.
- Uploads larger than `MAX_UPLOAD_BYTES` are rejected while the body is still streaming in, and
  the format is decided by file extension first, then by the part's content type.
- Rate limiting applies to `/search` and `/ask` only, per API key (or per client IP when auth is
  disabled), and only when `REDIS_URL` is set. If Redis is unreachable, requests are allowed.

## Examples

```bash
BASE=http://localhost:8000
AUTH=()                                 # API_KEYS not set
# AUTH=(-H "X-API-Key: $RAG_API_KEY")   # API_KEYS set

# Create a collection and keep its ID
COLLECTION=$(curl -s "${AUTH[@]}" -X POST "$BASE/v1/collections" \
  -H 'Content-Type: application/json' \
  -d '{"name": "handbook", "description": "Team handbook"}' | jq -r .id)

# Upload a document: 202 with the document and its ingestion job
JOB=$(curl -s "${AUTH[@]}" -X POST "$BASE/v1/collections/$COLLECTION/documents" \
  -F "file=@docs/architecture.md" | jq -r .job.id)

# Poll the job until it is "succeeded" (or "failed")
curl -s "${AUTH[@]}" "$BASE/v1/jobs/$JOB" | jq '{status, attempts, last_error}'

# Search: hybrid by default; try "vector" or "keyword"
curl -s "${AUTH[@]}" -X POST "$BASE/v1/collections/$COLLECTION/search" \
  -H 'Content-Type: application/json' \
  -d '{"query": "how are failed jobs retried?", "k": 5}' | jq '.results[] | {filename, heading, score}'

# Ask, as one JSON response
curl -s "${AUTH[@]}" -X POST "$BASE/v1/collections/$COLLECTION/ask" \
  -H 'Content-Type: application/json' \
  -d '{"question": "How are failed jobs retried?"}' | jq '{answer, blocks}'

# Ask, streamed as Server-Sent Events (-N turns off curl's buffering)
curl -N "${AUTH[@]}" -X POST "$BASE/v1/collections/$COLLECTION/ask" \
  -H 'Content-Type: application/json' \
  -d '{"question": "How are failed jobs retried?", "stream": true}'
```

A streamed answer has this shape (illustrative values; IDs and text shortened):

```text
event: sources
data: {"sources":[{"chunk_id":"6f1c...","document_id":"a0b2...","filename":"architecture.md","ordinal":4,"heading":"Job queue > Retries","text":"...","score":0.0328,"vector_rank":1,"keyword_rank":1}]}

event: block_start
data: {"index":0}

event: delta
data: {"index":0,"text":"Failed jobs are retried "}

event: block_start
data: {"index":1}

event: citation
data: {"index":1,"citation":{"source_index":0,"chunk_id":"6f1c...","document_id":"a0b2...","filename":"architecture.md","cited_text":"..."}}

event: delta
data: {"index":1,"text":"with capped exponential backoff and jitter."}

event: done
data: {"provider":"anthropic","model":"claude-opus-5-5","stop_reason":"end_turn","usage":{"input_tokens":2310,"output_tokens":96}}
```
