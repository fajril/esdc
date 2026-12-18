# `esdc serve`: operation and verification

The two generation endpoints, `POST /v1/chat/completions` and
`POST /v1/responses`, share admission, provider configuration, execution and
cleanup. Each request owns its history, tool calls, usage counters and stream.
Run the server behind an authenticated gateway on a trusted network. The
application does not authenticate callers or enforce per-user data permissions.

## Delivery and verification

1. **Data correctness.** Compare SQL results against DuckDB, including substring
   matches, aggregate counts, different files and replacement of a live dataset.
   Keep readers read-only and prove a writer can open the file after cleanup.
   Preserve exact search as the reference when evaluating approximate retrieval.
2. **Agent correctness.** Check call IDs through mixed and failed batches, stop
   for client tools, enforce the remaining tool budget before dispatch, preserve
   call/result pairs during compaction and bound independent reads. Run the TUI
   and agent tests alongside both HTTP protocols.
3. **Reusable work.** Separate provider-specific schemas from executable tools.
   Share clients and compiled graphs only across compatible requests. Exercise
   concurrent misses, credential changes, different external schemas, fallback,
   eviction and shutdown. Measure cold setup and warm paths separately.
4. **HTTP lifecycle.** Bound request admission before reading JSON. Carry one
   deadline and request ID from admission through the final send. Hold the slot
   through cancellation and cleanup. Test silent upstreams, slow clients,
   disconnects, saturated queues and invalid/oversized requests.
5. **Transport and cost.** Compare streamed and non-streamed results, event
   indexes, terminal signals, Unicode byte limits and supplied output caps.
   Record setup, waiting, invocation counts, tokens and time to first text.
   Benchmark real graph execution with deterministic inference in CI; use a
   representative set of labelled domain questions before tuning production
   prompt size, parallelism or approximate retrieval.

## Capacity planning

Limits are **per process**. Set environment variables before starting the
server. Use whole numbers for counts, sizes and timeouts. A worker owns its provider
runtime and connection pools. Start with one worker and measure memory, queue
time and load on the configured inference services.

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| `ESDC_SERVE_MAX_REQUESTS` | 16 | Active generation requests, including open streams |
| `ESDC_SERVE_MAX_QUEUE` | 16 | Extra requests allowed to wait; 0 rejects immediately |
| `ESDC_SERVE_QUEUE_TIMEOUT` | 5 | Maximum seconds in the admission queue |
| `ESDC_SERVE_TIMEOUT` | 300 | Total seconds, including queue, request body and generation |
| `ESDC_SERVE_MAX_BODY_BYTES` | 8388608 | JSON request body in bytes, including chunked uploads |
| `ESDC_SERVE_MAX_MESSAGES` | 1024 | Maximum history entries per request |
| `ESDC_SERVE_MAX_OUTPUT_TOKENS` | 8192 | Upper bound for a single model invocation |
| `ESDC_SERVE_MAX_LLM` | 4 | Concurrent model invocations |
| `ESDC_SERVE_MAX_TOOLS` | 8 | Concurrent tool invocations |
| `ESDC_SERVE_WARM_PROVIDERS` | false | Construct the default provider chain and reusable graph without inference |
| `ESDC_SERVE_WARM_EMBEDDINGS` | false | Send a probe to the configured embedding service before readiness |
| `ESDC_SQL_WORKERS` | 4 | Thread pool for database tools, range 1–16; at most 16 submitted jobs |
| `ESDC_SQL_CACHE_TTL` | 604800 | SQL cache retention in seconds; overrides `cache.sql_ttl`; 0 bypasses the cache |

Both warmups are opt-in. An unavailable provider chain or a failed embedding
warmup prevents readiness when requested. A cold provider build discovers
the context windows of the configured branches in order. The worker caches
up to 16 provider configurations and 16 compiled graphs, merges concurrent
builds, and closes retired clients after the last lease. Discovery waits up to
2 seconds per lookup, with a one-hour TTL and a 30-second failure backoff.
OpenTerminal and client-defined tool schemas get request-specific graphs.
Bindings are prepared on first use of each tool set.

Configure `connections` and `models` with `esdc configs`. For an offline
deployment, point the required tasks at services on the trusted network
and check their availability with `esdc corpus warmup`. Each worker admits
eight concurrent embedding requests and rejects excess calls. SQL-only
queries do not need an embedding service. Pre-provision the matching DuckDB
extensions (`vss`, `spatial`, `fts`); first use can otherwise require
downloads. For OpenAI models, preflight token counting uses a loaded tokenizer,
a verified local `o200k_base` or `cl100k_base` vocabulary, or a character
estimate. To populate the vocabulary cache, run
`uv run python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'`
before startup with the same `TIKTOKEN_CACHE_DIR` as the service. Missing or
damaged files fall back to estimation without a request-time download.

Optional LadybugDB FTS
uses a locally installed extension. When unavailable, graph search builds an
in-memory BM25 index per node table on first use. This fallback matches literal
words without Indonesian stemming, so rankings can differ. Graph traversal
remains available independently.

### Model and tool budgets

The effective output allowance is the smallest of the server limit, the
client's positive limits and a quarter of the smallest known provider context
window (rounded down, minimum one token). Chat accepts `max_tokens` and
`max_completion_tokens`; Responses accepts `max_output_tokens`. Title and tag
requests have additional ceilings of 64 and 128 tokens. The graph reserves
the same allowance when fitting instructions, tool schemas, recent history
and complete call/result pairs before each invocation. Allow for estimation
error on providers without a matching local tokenizer.

One request may involve several model invocations. Each has a 120-second
timeout within the request deadline. At most 50 tool attempts are admitted,
including failed, repeated and client calls. Independent reads can overlap
up to four at a time per batch. The graph can expand a focused tool set on
errors, inconclusive evidence or a second tool round. In Responses, a client
tool call ends the run for handoff; send its result back with the same
`call_id`. Chat Completions runs tools on the server. Both APIs accept
`developer` instructions as system messages. Responses also accepts a list
of messages with just `role` and `content`. Built-in tools use identifiers
such as `sql_executor` on the provider connection. Histories containing the
older display names such as `SQL Executor` are accepted.

### Data access and search

- Chat tools use `database.path` from `config.yaml` when set, otherwise the
  main DuckDB file (`ESDC_DB_FILE`, `database_path` or the default). Keep the
  chat file's corpus and dossier projections in sync with the operational SQLite
  registry. The entity graph reads a committed SQLite snapshot and checks its
  knowledge generation on reuse. Standardized multi-year queries group each WAP separately,
  including within project classes and stages.
- HTTP SQL Executor accepts a single `SELECT` against the configured chat
  database. It attaches that file read-only to a private DuckDB instance
  with external access and Python replacement scans disabled. Other readers
  can still load their extensions. Use trusted database files and views.
  Isolate the process and set memory limits for deployments accepting
  untrusted input; a large analytical query can still consume native memory.
- SQL preserves the original substring predicates, ordering, limit and offset.
  The preview contains at most 50 rows and the exact row count. The remaining
  result is drained in batches of 512. Large sorts, joins and counts can still
  scan the complete input. Search tools accept limits of 1–100, with 0–100
  extra semantic candidates for document aggregation. Exact document totals
  remain independent of the displayed page. `read_document` returns up to
  8,000 Markdown characters; follow `next_offset` for the next page.
- A database revision includes the file identity, timestamps, WAL and a
  generation marker beside the database. Cache keys also distinguish local
  and HTTP SQL, formatter versions, filters and ranking settings. Volatile
  and unrecognized SQL bypasses result caching. The remarks and document
  caches fill independently. Remarks retain exact cosine ranking.
- SQL Executor has a 30-second budget including worker queueing. Semantic
  and document searches allow up to 120 seconds within the HTTP deadline.
  Cancellation interrupts active DuckDB connections. A shared read continues
  until the last waiter leaves. Native work already in progress can finish
  after disconnection; its worker slot stays reserved through cleanup. Idle
  connections do not hold CLI writers out. A file replaced mid-read can
  require a retry once earlier readers close.

### HTTP, streaming and diagnostics

Set `stream` explicitly to select SSE (`true`) or JSON (`false`). Chat
Completions defaults to JSON. When `stream` is omitted, Responses returns
JSON for `Accept: application/json` (including the OpenAI Python SDK) and
keeps the original SSE default for clients sending `Accept: */*`.

`GET /v1/models` bypasses generation admission. A full queue returns HTTP 503
with `Retry-After`, an oversized input returns 413, a stalled upload returns
408, and a generation timeout before streaming returns 504. The deadline
includes admission, upload and generation. A blocked send has at most one
extra second for the final frames. Keepalive comments every 15 seconds do
not reset the deadline.

After SSE headers, inspect the terminal error or `response.incomplete` /
`response.failed` event. A connected client receives a single `[DONE]`.
Failover stops once a provider emits text or reasoning during an invocation.
Chat preserves any partial text and puts the diagnostic in the final chunk's
`error` field. Each SSE frame fits in
131,072 UTF-8 bytes. Reconstruct text, reasoning and function arguments from
their ordered deltas. Repeated snapshots can contain abbreviated display text,
item references or `arguments_omitted: true`. Never execute omitted arguments
as an empty object. The model's tool observation and the client's display
copy are limited separately to 10,000 and 40,000 characters.

Responses includes OpenWebUI's `source_citation` annotation and `source` on
the corresponding tool output. SQL citations name the queried ESDC table
or view when DuckDB's parse identifies a single source. Ambiguous statements
use `chat_database`. The OpenAI Python SDK can read the answer, but may
emit Pydantic serialization warnings for this custom annotation when
assembling or exporting a response.

For logging, an explicit `--log-level` overrides `ESDC_LOG_LEVEL`, then
`logging.server.level`, then `logging.level`. `logging.server.file` and
`logging.server.console` override the shared file/console settings. Monitor
`X-Request-ID` and the matching `END` log at `INFO`. The log covers cleanup
and includes queueing, model and tool durations, cache counters, event-loop
lag, `first_token_ms`, `first_text_ms` and bytes sent when available. The
worker aggregates reported usage across model turns. Failed attempts and
fallbacks have separate counters; missing provider usage cannot be billed
from these logs. Set `stream_usage: true` in compatible provider configs
only if the endpoint supports streaming usage. The CLI uses a 2,048-record
logging queue and reports dropped records at shutdown.

## Repeatable checks

```sh
uv run pytest -q tests/test_generation_lifecycle.py tests/test_serve_protocol_integration.py tests/test_keepalive.py
uv run pytest -q tests/test_serving_queries.py tests/test_sql_worker.py tests/test_duckdb_read_only.py
uv run --with pytest-benchmark pytest -q tests/performance/benchmark_serve.py --benchmark-only
```

The protocol tests exercise concurrent Chat Completions and Responses clients
against a simulated OpenAI transport, then dispatch a mixed batch against a
temporary DuckDB file. The benchmark measures warm ASGI requests with 0, 2
and 10 sequential tool rounds, the real graph and deterministic model and SQL
replies. It checks that each expected SQL call actually ran. Compare results on
an idle machine. Provider inference, native query time and network delays are
separate measurements.

### Local measurements

Historical comparison of snapshot `56bfd0b` with `4925b99` before integration
with `develop`, on Linux, CPython 3.11 and DuckDB 1.5.2. The ASGI
probe used a real graph with deterministic OpenAI-compatible model and SQL
replies, no network, and logging off. Each scenario used one warmup and
seven timed requests. The host was shared; the table reports the comparison
repeated during a quieter period. Repeat on the deployment host before
setting service objectives.

| Measurement | Baseline | Updated |
| --- | ---: | ---: |
| Median elapsed time, 0 / 2 / 10 sequential SQL rounds | 88.22 / 201.37 / 844.16 ms | 6.07 / 15.60 / 47.84 ms |
| Median process CPU, same requests | 87.71 / 199.99 / 812.94 ms | 5.94 / 15.43 / 47.42 ms |
| Metadata lookups for 24 requests, one configuration | 24 | 1 |
| First factual prompt + schemas, estimated with `o200k_base` | 17,907 tokens, 12 tools | 1,763 tokens, 3 tools |
| Startup to `uvicorn.run` (median of 3 fresh processes) | 4.99 s | 1.34 s |
| Startup peak RSS over those three runs (median) | 291.6 MiB | 122.3 MiB |
| Responses wrapper, 100 messages, CLI `--log-level warning` | 315.0 ms | 2.1 ms |
| Peak Python allocations fetching 250,000 rows, exact count | 46,323 KiB | 102 KiB |
| SSE argument deltas for 10,000 characters | 1,000 frames, 211,897 bytes | 1 frame, 10,195 bytes |

Warm non-streaming Chat Completions, no tool calls, 64 requests at each
concurrency. Percentiles use nearest rank. With this sample size p99 is the
slowest observation. All responses were checked for the expected text.

| Clients | Baseline p50 / p95 / p99 (ms) | Updated p50 / p95 / p99 (ms) | Requests/s, baseline → updated |
| ---: | ---: | ---: | ---: |
| 1 | 81 / 95 / 107 | 5 / 12 / 83 | 11.96 → 147.45 |
| 4 | 303 / 382 / 510 | 17 / 23 / 25 | 11.65 → 207.68 |
| 8 | 626 / 804 / 854 | 29 / 33 / 33 | 11.20 → 247.74 |
| 16 | 1,293 / 1,485 / 1,520 | 54 / 73 / 77 | 11.04 → 248.78 |

A separate simulation mixed both endpoints, streaming and non-streaming,
and histories of 1, 20 and 100 messages. All 192 requests at concurrency 16
returned their own marker. RSS after each 48-request batch was 230.5, 230.7,
230.8 and 230.8 MiB. One metadata lookup served all batches. No other asyncio
tasks remained after shutdown. This short run excludes local GGUF models.

The domain regression fixture uses real DuckDB rows. For the national reserve
query, both Responses modes return the 2024 middle estimate (225 MSTB and
11 BSCF), excluding the previous year and the high estimate. The output
and annotation identify `nkri_resources`. The model chooses the tool through
a scripted reply, so this verifies data handling and citation propagation.

For staging, repeat both endpoints with streaming on and off, cold and warm
workers, short and long histories, and cache hits and misses. Include slow
clients and disconnects. Check peak RSS and VRAM after loading real models,
time to first text, error rates and token usage per correct answer. Verify
units, year, uncertainty, numbers and citations against labelled questions
and a fixed database revision.
