#!/usr/bin/env bash
# End-to-end check against a running stack: create a collection, upload a document, wait for
# the worker to ingest it, search in every mode, and stream an answer.
#
#   ANSWER_PROVIDER=extractive EMBEDDER=hashing docker compose up -d --build --wait
#   scripts/smoke.sh                     # BASE_URL defaults to http://localhost:${API_PORT:-8000}
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:${API_PORT:-8000}}"
NAME="smoke-$(date +%s)"

json() { python3 -c "import json, sys; print(json.load(sys.stdin)$1)"; }
fail() { echo "smoke: $*" >&2; exit 1; }

collection=$(curl -fsS -X POST "$BASE_URL/v1/collections" \
  -H 'Content-Type: application/json' -d "{\"name\": \"$NAME\"}" | json "['id']")
trap 'curl -fsS -o /dev/null -X DELETE "$BASE_URL/v1/collections/$collection" || true' EXIT
echo "collection $collection"

document=$(curl -fsS -X POST "$BASE_URL/v1/collections/$collection/documents" \
  -F "file=@docs/architecture.md;type=text/markdown" | json "['document']['id']")

status=pending
for _ in $(seq 1 60); do
  status=$(curl -fsS "$BASE_URL/v1/documents/$document" | json "['status']")
  [[ $status == ready || $status == failed ]] && break
  sleep 2
done
[[ $status == ready ]] || fail "document is $status, expected ready"
echo "document $document ready"

for mode in keyword vector hybrid; do
  hits=$(curl -fsS -X POST "$BASE_URL/v1/collections/$collection/search" \
    -H 'Content-Type: application/json' \
    -d "{\"query\": \"what happens when a worker crashes\", \"mode\": \"$mode\", \"k\": 3}" \
    | json "['results'].__len__()")
  [[ $hits -gt 0 ]] || fail "$mode search returned no results"
  echo "search $mode: $hits results"
done

stream=$(curl -fsSN -X POST "$BASE_URL/v1/collections/$collection/ask" \
  -H 'Content-Type: application/json' \
  -d '{"question": "What happens when a worker crashes?", "stream": true}')
grep -q '^event: citation' <<<"$stream" || fail "ask stream has no citations"
[[ $(grep '^event: ' <<<"$stream" | tail -1) == "event: done" ]] \
  || fail "ask stream did not end with a done event"
echo "ask: $(grep -c '^event: ' <<<"$stream") events, cited, ended with done"
