# `lattice serve` HTTP API

The README shows one `curl` example against `/v1/chat/completions`. This document covers
the rest of the surface: exact request/response shapes, streaming, error responses, validation
order, and behavior that is easy to get wrong if you only read the happy path. Everything below
was verified against `crates/serve/src/bin/lattice/main.rs`'s `mod serve` (the `lattice serve`
subcommand's implementation) and confirmed live against a running server built from this
repository.

## A naming note before anything else

This codebase has **two** separately built HTTP servers with confusingly similar names:

- **`lattice serve`** — a subcommand of the unified `lattice` CLI binary
  (`crates/serve/src/bin/lattice/main.rs`). This is the general-purpose, OpenAI-compatible server
  the README documents (its Quick start), with an active development
  history (unified-CLI ADR-063, SSE streaming, stop sequences, native Q4 checkpoint support,
  `lattice doctor` preflight). **This document is about `lattice serve`.**
- **`lattice_serve`** — a separate, standalone binary
  (`crates/serve/src/bin/lattice_serve/main.rs`), purpose-built as the internal HTTP daemon the
  macOS Lattice Studio app spawns and talks to (introduced in PR #435). It has its own, narrower
  route set (`GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
  `POST /v1/messages`, `POST /v1/embeddings`, `GET /v1/lora`, `POST /v1/lora/load`, `POST /v1/lora/unload`,
  `GET /metrics`) and its own disconnect-cancellation behavior (PR
  #552/#606); `lattice serve` gained an equivalent mechanism later (ADR-080 C2, issue #744 — see
  "Streaming" below), so this is no longer a difference between the two binaries. It is not what
  the README documents, and it is out of scope for this document -- with one
  exception worth flagging here: `lattice_serve`'s `GET /metrics` (issue #583) carries the same
  "no authentication" posture described below for `lattice serve`'s routes, and it is bound by the
  same `--host`/loopback-default rule. Do not point `--host` at a non-loopback address for either
  binary without an external auth layer (reverse proxy, firewall) in front -- `/metrics` exposes
  request volume/latency/error-rate shape to anyone who can reach the listening address. Both
  binaries also have a `POST /v1/embeddings` route. Both take a text model in `--embedding-model`
  (EmbeddingGemma 2, Qwen3-Embedding or a BERT-family model), and `lattice serve` can also pool text and
  inline-data-URI images through a loaded vision-language checkpoint. See
  [`docs/capability-matrix.md`](capability-matrix.md) for the request and response shapes and the
  error codes of `lattice_serve`.

`lattice_serve` reads the model family and writes the route markers described below the same way
`lattice serve` does (`model_type` in `config.json`, `[route] selected ...` at startup), with one
difference in the table: its Qwen3.5 checkpoints always run on the Metal worker, a safetensors
directory included, so the selection line reads `backend=metal` for both formats. A Gemma 4 E2B
safetensors text checkpoint runs on the CPU through the same worker queue as Qwen, so `--max-pending`,
disconnect cancellation and `GET /metrics` behave as they do for Qwen, and each request leaves one
`[route] served family=gemma4 backend=cpu mode=<stream|nonstream> driver=shared ...` line. What Gemma 4
cannot serve is refused by name and never falls back: `stop` strings, a positive `reasoning_budget`
and typed content parts answer `400 unsupported_feature`; image content answers `400 vision_unsupported`;
`response_format` of type `json_schema` answers `400 unsupported_feature`; a `lora` selection on a chat
request and every `/v1/lora` route answer `400 lora_unsupported_backend`. Message text never becomes a
template token: `<bos>`, `<|turn>`, `<turn|>`, `<|channel>` or any other token's spelling inside a message is
tokenized as ordinary text, and content holding U+FDD0 or U+FDD1, the two noncharacters the prompt reserves
for its markers, answers `400 invalid_messages`. `POST /v1/embeddings` is
unchanged, because it is served by the separately loaded `--embedding-model`. A Gemma 4 checkpoint in the
Q4 format ends startup with `gemma_metal_unsupported`, and the options that configure Qwen-only features
(`--preload-vision`, `--tokenizer-dir`, `--max-resident-adapters`, `--max-resident-adapter-bytes` and a
positive `--reasoning-budget`) end startup with an `unsupported_feature:` error on a Gemma 4 checkpoint.

If you arrived here from an issue or note that points at `lattice_serve.rs` specifically: the
README's actual HTTP API example — the thing that issue was asking to be expanded — targets
`lattice serve` (the CLI subcommand), not the standalone `lattice_serve` binary. This document
covers the one the README documents.

## Starting the server

```bash
# CPU (safetensors checkpoint)
cargo build --release -p lattice-serve --bin lattice --features f16
./target/release/lattice serve --model ~/.lattice/models/qwen3.5-0.8b --port 8080

# Metal GPU (native Q4 checkpoint) — see docs/q4-quantization.md for producing one
cargo build --release -p lattice-serve --bin lattice --features metal-gpu,f16
./target/release/lattice serve \
  --model ~/.lattice/models/qwen3.5-0.8b-quarot-q4 \
  --tokenizer-dir ~/.lattice/models/qwen3.5-0.8b \
  --port 8080
```

The model directory's contents pick the backend automatically: a `model.safetensors` file (or
`.index.json` for a sharded checkpoint) selects the CPU path; the presence of any `*.q4` file
selects the Metal path (requires the `metal-gpu` feature at build time — without it, a Q4
directory is rejected with a clear error rather than silently falling back to CPU). `--model-id`
lets you set the identifier clients must send back in `"model"`; if omitted, it's derived from the
model directory's basename (`qwen3.5-0.8b`, `qwen3.5-0.8b-quarot-q4`, etc.).

The model family is read from the top-level `model_type` in the directory's `config.json`. A Gemma 4
E2B text checkpoint (`model_type` `gemma4`, safetensors) is served on the CPU backend, streaming and
non-streaming, with the checkpoint's own chat template; `logprobs`, `stop` strings, a positive
`reasoning_budget`, images and typed content parts are refused, and runtime LoRA adapters are not
available. Gemma 4 has no Metal
backend: a Gemma 4 checkpoint in the Q4 format is refused at startup with
`gemma_metal_unsupported`, and the server does not start. An Inkling 2 checkpoint (`model_type`
`inkling2_loop`, safetensors) is served on the CPU backend, text only. Every other directory is routed
as Qwen3.5.

On a Qwen3.5 route the template's `<|im_start|>`, `<|im_end|>`, `<think>` and `</think>` are written as
their tokens and never come from message text: those spellings inside a message, and the spelling of any
token the tokenizer file marks special, are tokenized as ordinary text, and content holding U+FDD0 or
U+FDD1 answers `400 invalid_messages`. Every other added token of the tokenizer file is matched in
message text, as the checkpoint's own template output is tokenized. On the published Qwen3.5 tokenizer
those are `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` and the six
fill-in-the-middle and repository spellings (`<|fim_prefix|>`, `<|fim_middle|>`, `<|fim_suffix|>`,
`<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>`), so these spellings inside a message are encoded as
their tokens. Text a client passes through from another source can therefore spell a tool call or a
tool response that the model reads as one.

The server writes route markers to stderr: `[route] selected family=... backend=... format=...` once at
startup, and for each request answered on a CPU route one `[route] served family=... backend=cpu
mode=... driver=shared opened=N consumed=M` line. `driver=shared` is printed only when the shared decoder
driver opened at least one prediction for that request.

Startup output:

```
Loading model from ~/.lattice/models/qwen3.5-0.8b...
Model loaded. Serving as 'qwen3.5-0.8b'.
Listening on 127.0.0.1:8080  (model: qwen3.5-0.8b, max_tokens default: 256)
  POST /v1/chat/completions
  GET  /health
```

That printed route list is a startup banner, not the full route table — it only echoes two of the
routes below. This is the complete router:

```rust
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(root))
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/messages", post(messages))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/lora", get(lora_list))
        .route("/v1/lora/load", post(lora_load))
        .route("/v1/lora/unload", post(lora_unload))
        .route("/v1/router/feedback", post(router_feedback))
        .route("/v1/router/episodes", get(router_episodes))
        .layer(DefaultBodyLimit::max(REQUEST_BODY_LIMIT_BYTES))
        .with_state(state)
}
```

`GET /` and `GET /v1/models` return an engine-identity document and a single-entry OpenAI model
list, respectively. `POST /v1/embeddings` is always routed, but needs an embedding checkpoint:
either `--model` names an unquantized vision-language checkpoint, or `--embedding-model <DIR>` loads
a model of its own: EmbeddingGemma 2, Qwen3-Embedding, a BERT-family model or a vision-language checkpoint. Without either, every request to it returns 400 `vision_unsupported` (see "`POST /v1/embeddings`" below). The three `/v1/lora*` routes
are covered in "Resident LoRA adapters and per-request selection" below. `POST /v1/messages` takes
requests in the Anthropic Messages format. The two `/v1/router` routes belong to a server started
with `--router-state`. A checkpoint with a `decider_config.json` also gets `POST /v1/systemone`, see
the [serve README](../crates/serve/README.md). There is no `/v1/completions` or any admin/metrics
endpoint.

Shut down with Ctrl-C, or with SIGTERM on Unix:

```
^CShutdown signal received, draining connections...
```

The server stops accepting connections and gives tracked HTTP/1 connections up to five seconds to
drain. If every connection cooperates, the process exits normally. If that interval expires, the
server aborts the remaining connection tasks, allows up to three more seconds for cancellation
cleanup, and then exits with status 1 even if cleanup completed during that second interval. This
hard exit is a last resort: because it skips Rust destructors, it can truncate in-flight responses,
leave files partially written, and discard unflushed telemetry. A second signal does not shorten
these fixed shutdown intervals.

### Reading CPU weights in place

`--mapped-weights` serves a dense Qwen3.5 BF16 checkpoint with its large matrices read from a mapped
file instead of held in memory. It works on Linux and macOS, for a checkpoint with a single
`model.safetensors`. Its value is a `sha256sum` listing of the checkpoint's files:

```bash
cd ~/.lattice/models/decider-0.8b
# On macOS, `shasum -a 256` writes the same listing.
sha256sum config.json tokenizer.json model.safetensors decider_config.json > ../decider-0.8b.sha256
lattice serve --model ~/.lattice/models/decider-0.8b \
  --mapped-weights ~/.lattice/models/decider-0.8b.sha256
```

Scores and replies are those of `--cpu-weight-store bf16`. What changes is where the matrices live:
the operating system can drop the pages of a mapped file and read them back from disk, so a request
can take longer while other programs need the memory.

Measured on an M4 Mac with 16 GB: beside a process holding 10 GiB, the 95th percentile of 400 replies
was within 1% of the in-memory store's, which had a process holding 7 GiB beside it. Where the system
had dropped the pages, up to three replies in a row took longer while they were read back, at most
1.1 s against the usual 0.17 s. That process held its memory steadily. One that keeps growing and
shrinking makes the server pay this again each time.

- **The listing.** Each line is a lower-case SHA-256, two spaces and a bare file name. It names
  `config.json`, `tokenizer.json`, `model.safetensors` and, when the directory has one,
  `decider_config.json`, each once and nothing else. A line that is not in this form is refused with
  its number.
- **The copy.** Startup copies the listed files into `~/.lattice/weight-snapshots`, checks the copy
  against the listing, and from then on reads nothing from the checkpoint directory. A mismatch is
  refused and the copy is removed. Every start copies again.
- **The source files.** They belong to the user running the server and have one link each. Symbolic
  links are refused, so a download cache that keeps its files elsewhere has to be copied into a plain
  directory first.
- **Disk.** The copy takes the checkpoint's size. All copies together are limited to 4 GiB, and
  startup is refused when the volume does not have the room. The volume is a local APFS one on macOS,
  and ext4, XFS or Btrfs on Linux. A container's own overlay and tmpfs are refused, so mount a volume
  at `~/.lattice` there.
- **Removal.** An orderly shutdown removes the copy. One left by a killed server, by the hard exit
  above, or by an error later in startup is removed by the next start with files of the same names
  and lengths. One whose files have other lengths counts against the limit until you delete it, with
  no server running. If the server was killed while it was still copying such files, the next start is
  refused and names the directory to delete.
- **Embeddings.** The model's own pooled embeddings are off in this mode. `--embedding-model <DIR>`
  loads an embedder of its own, held in memory.

## Auth, rate limiting, and concurrency

Auth and rate limiting are not implemented today — worth stating explicitly, since issue #601
asks for it. Both backends have a per-request admission cap (see below), which is a different
thing from rate limiting: they bound outstanding work on the backend, not requests per client or
per unit time.

- **No authentication.** There is no API-key check, bearer-token check, or any other
  `Authorization` handling anywhere in the router — none of the routes shown above (or the
  body-size layer wrapping them) adds one. Anyone who can reach the listening address can call
  any of them.
- **No rate limiting.** There is no request-count or IP-based throttling middleware in front of the
  handlers. The only overload/admission controls are the 1 MiB body-size cap already shown above
  and the per-backend admission caps described next. Request validation (shape, bounds, sampling
  parameters, unsupported fields — see `crates/serve/src/serve/contract.rs`) also rejects
  requests before generation, but is a separate class of check from overload/rate control.
- **CPU backend: bounded concurrent generations.** Each CPU request's `generate` call runs as
  blocking work on a Tokio blocking-pool task (`tokio::task::spawn_blocking`,
  `crates/serve/src/serving_cpu_host.rs`), so concurrent CPU requests run at once up to the cap
  below and contend for the same cores and memory.
  `lattice serve --max-cpu-requests <N>` (default 2, ranged to
  `1..=tokio::sync::Semaphore::MAX_PERMITS`; the earlier name `--max-cpu-generations` still
  parses) is the admission cap on this path, shared by chat
  generations and `/v1/systemone` scoring requests: it is a concurrency limit, not a queue, so a
  request that arrives while `N` CPU requests of either kind are already in flight is rejected
  immediately with HTTP 503 `server_busy` rather than waiting. It is a resource guard, not a
  throughput setting: each admitted generation holds one serving runtime and its KV cache, and
  concurrent generations contend for the same CPU cores, so an operator with spare cores and memory
  can raise it. The permit is held for the whole blocking generation, so it frees on completion,
  error, or a cancelled stream, never when the HTTP future is dropped on client disconnect. The
  Q4/Metal backend ignores this flag.
  By default the parallel work inside each CPU request (prefill, scoring) runs on the process-wide
  rayon pool, one thread per core or `RAYON_NUM_THREADS` when set. `lattice serve --cpu-threads <N>`
  runs each CPU generation and `/v1/systemone` scoring request alone on a pool of `N` threads
  instead, one pool per request running at a time, so the CPU backend uses up to `N` times
  `--max-cpu-requests` threads (`2N` with the default cap of 2). No two requests share a pool,
  so one request never waits on another's work. The first pool starts at startup and the others the
  first time that many requests run together; each is kept for later requests. The flag does not
  change how many requests are admitted. On macOS the matrix multiplies run in Accelerate, which
  uses its own threads outside these pools, so there the bound covers the rest of the computation.
  The Q4/Metal backend ignores this flag too.
- **Metal/Q4 backend: effectively concurrency-1, with a bounded pending-job admission cap.** All
  Metal generation is funneled through one dedicated worker thread (an `mpsc` channel into a
  single OS thread holding the `!Send` Metal state, `crates/serve/src/serving_worker.rs`),
  a deliberate design choice matching how one local GPU device actually works, not an oversight.
  Two concurrent requests against a Q4-backed `lattice serve` run back-to-back, not in parallel;
  the later request's connection simply stays open until its turn in the channel comes up, up to
  `DEFAULT_MAX_PENDING_JOBS = 32` jobs queued or in flight at once by default (issue #932). This is
  the only cap on this backend: `--max-cpu-requests` does not apply to it. Both `lattice serve`
  and `lattice_serve` accept a `--max-pending <N>` startup flag to override this
  default, ranged to `1..=tokio::sync::Semaphore::MAX_PERMITS` (`crates/serve/src/bin/lattice/main.rs`,
  `crates/serve/src/bin/lattice_serve/main.rs`). A request submitted while the cap is already full
  is rejected at the worker's admission boundary (`MetalWorkerClient::submit_with_lora`'s
  `try_acquire_owned`, `crates/serve/src/serving_worker.rs`) before any Metal
  generation work happens. The HTTP handler has already tokenized the rendered prompt during
  request preparation ahead of that point (`prepare_chat_request`'s `tokenize_len` call in
  `crates/serve/src/bin/lattice/serve.rs`, versus the later `submit_with_lora` call in the
  same handler), so this is not an end-to-end pre-tokenization guarantee, with:

  ```json
  {
    "error": {
      "message": "too many outstanding requests; the inference worker's pending-job queue is full, retry shortly",
      "type": "server_error",
      "code": "server_busy",
      "param": null
    }
  }
  ```

  HTTP 503. This applies to both the streaming and non-streaming paths, and the rejection happens
  before an SSE stream is ever committed to on the streaming path, so a client always gets a clean
  JSON error body rather than a stream that starts and then fails.

None of this makes `lattice serve` unsafe to run locally or behind your own reverse proxy that adds
auth and rate limiting — it just means `lattice serve` itself provides neither (the per-backend
admission caps are overload guards, not auth or rate-limiting mechanisms), so don't expose it
directly to an untrusted network.

## `GET /health`

```
$ curl -s http://127.0.0.1:8080/health
{"status":"ok"}
```

Always 200 once the server is listening; there's no dependency check behind it (it doesn't verify
the model is still loadable/usable, just that the process is up and routing requests).

## `POST /v1/chat/completions` — non-streaming

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [{"role": "user", "content": "Say hello in exactly 3 words."}],
    "max_tokens": 32,
    "temperature": 0.0
  }'
```

Real response (captured against a running server in this repo):

```json
{
  "id": "chatcmpl-1783130141-0",
  "object": "chat.completion",
  "created": 1783130141,
  "model": "qwen3.5-0.8b",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "<think>\n\n</think>\n\nHello!" },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 16, "completion_tokens": 6, "total_tokens": 22 }
}
```

Notes on real fields you'll see:

- `id` is `chatcmpl-{unix_seconds}-{request_counter}` — the counter is a per-process
  `AtomicU64` that makes IDs unique across concurrent requests within the same second, not a
  globally unique/opaque token.
- `content` can include Qwen3.5's `<think>...</think>` reasoning block as a literal prefix in the
  message text — this server does not separate reasoning from the final answer into different
  response fields (no OpenAI-style `reasoning_content`); it's all one `content` string, exactly as
  the model emitted it. An empty `<think>\n\n</think>` before the real answer, as above, is normal
  for a simple prompt. An Inkling 2 checkpoint is the exception: the reasoning messages of its reply
  are returned in a separate `reasoning_content` string on the message, the field name
  OpenAI-compatible servers commonly use, and the key is absent when the reply has none (ADR-106
  section i). `usage.completion_tokens` counts the reasoning tokens too.
- `finish_reason` is `"stop"` when generation ended via EOS/stop-token/stop-string, `"length"` when
  the `max_tokens` budget was exhausted first. There is no `"content_filter"` or `"tool_calls"`
  value — those OpenAI finish reasons don't apply here.

### Request fields

```rust
pub struct ChatCompletionRequest {
    pub lora: Option<Vec<LoraSelection>>,            // resident-adapter selection, three states; see "Resident LoRA adapters" below
    pub model: Option<String>,                       // required, must match the served model_id
    pub messages: Vec<Message>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,        // total cap; equal max_tokens + max_completion_tokens uses the total cap
    pub temperature: Option<f32>,                    // default 0.7, range [0.0, 2.0]
    pub top_p: Option<f32>,                          // default 0.9, range (0.0, 1.0]
    pub top_k: Option<usize>,                        // accepted, ignored by this server (a daemon-only sampling extension)
    pub min_p: Option<f32>,                          // accepted, ignored by this server (a daemon-only sampling extension)
    pub repetition_penalty: Option<f32>,             // accepted, ignored by this server (a daemon-only sampling extension)
    pub seed: Option<u64>,
    pub stream: Option<bool>,
    pub stream_options: Option<ChatStreamOptions>,   // {"include_usage": true}; only with stream: true
    pub stop: Option<Value>,                         // string, or array of 1-4 non-empty strings
    pub reasoning_budget: Option<usize>,             // optional; see "reasoning_budget" below
    pub chat_template_kwargs: Option<Value>,         // only {"enable_thinking": true or false} is accepted
    pub reasoning_effort: Option<String>,            // Inkling 2 only (ADR-106 section i); accepted and ignored by Qwen3.5 and Gemma 4
    pub response_format: Option<ResponseFormat>,     // only {"type": "text"} accepted
    pub tools: Option<Value>,                        // rejected if present
    pub tool_choice: Option<Value>,                  // rejected if present
    pub logprobs: Option<bool>,                      // see "logprobs" below
    pub top_logprobs: Option<usize>,                 // 0-20; requires logprobs: true (see "logprobs" below)
    pub n: Option<usize>,                            // rejected if 0 or > 1
}
```

`reasoning_budget` (#831) sets an upper bound, in tokens, on Qwen3.5's `<think>...</think>`
reasoning block before the final answer. Omitted or explicit `null` means no budget. An explicit
`0` is treated the same as omitted (falls back to no budget), not as "force zero reasoning
tokens." A malformed value — anything that isn't a positive integer scalar, e.g. a string or a
nested object/array — is rejected with 400 `invalid_request_body`, the same as any other
type-mismatched field on a profile that honors it; it is not silently ignored. With `max_tokens`
alone, it is added to the answer allowance for context admission (`prompt + max_tokens +
reasoning_budget + 1 <= max_context`).

The [OpenAI reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
defines `max_completion_tokens` as “An upper bound for the number of tokens that can be generated
for a completion, including visible output tokens and reasoning tokens.” Lattice applies this as a
total cap on generated IDs, including reasoning, a forced close and answer tokens. It reserves no
answer tokens: generation can stop at the cap during reasoning. The context check is `prompt +
max_completion_tokens <= max_context`. A non-null equal pair of `max_tokens` and
`max_completion_tokens` uses this total-cap interpretation; conflicting values are refused. The
usage count is the engine's generated-ID count, which excludes terminal stop IDs on the shared
driver.

`message.content` accepts either a plain string or an OpenAI-style content-parts array. Text parts
use `{"type": "text", "text": "..."}`. A vision-capable Metal checkpoint also accepts one
`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` part on a user
message; JPEG uses `data:image/jpeg;base64,...`. The image may appear between text parts and keeps
that position in the rendered multimodal prompt. The decoded payload is capped at 48,000 bytes,
the declared pixel dimensions are capped at 2048px per side, and each serving image is capped at
256 pre-merge patches (overridable via the `LATTICE_VISION_MAX_PATCHES` environment variable,
which falls back to 256 for any unset, empty, malformed, zero, or negative value) and 16 MiB of
preprocessed patch data — an image over any of those three budgets is rejected with 400
`image_dimensions_exceeded`. The server does not resize an image: both sides must be a multiple of
`patch_size * spatial_merge_size` from the checkpoint's vision configuration, which is 32 pixels for
Qwen3.5. An image of another size, and a payload that is not a decodable PNG or JPEG, are rejected
with 400 `invalid_image`. The budgets are checked first, so an image that is both over a budget and
not a multiple is rejected with `image_dimensions_exceeded`.
Image requests must use `stream: false` (or omit `stream`) until the multimodal decoder supports
incremental deltas. Remote URLs are never fetched, multi-image requests are rejected, and a
text-only/CPU model returns 400 `vision_unsupported`. An image combined with
`response_format.json_schema` or a nonzero `reasoning_budget` is rejected with 400
`image_unsupported_combination` before the request reaches the shared Metal worker. A transient
failure loading the vision checkpoint's weights returns 400 `vision_load_failed`; the load is
retried on the next image request rather than failing every subsequent request for the life of the
process. Audio/file parts remain unsupported rather than being silently dropped.

`messages[].role` must be `"system"`, `"user"`, or `"assistant"`; `"tool"` and `"developer"` are
explicitly named and rejected (`"role 'tool' is not supported by this server"`); anything else
gets a generic `"unsupported role '...'"` message.
Nonempty or malformed `messages[].tool_calls` is rejected with `unsupported_feature`; omitted,
`null`, or empty arrays are accepted as absent.

### Validation order

Requests are validated in a fixed sequence; the first failure wins. Useful to know so you can
predict which error you'll get when more than one thing is wrong with a request:

1. JSON body parses and is under the 1 MiB limit.
2. `reject_unsupported`: `tools`/`tool_choice` present, `n = 0` or `n > 1`, `response_format.type != "text"`,
   and `stream: true` combined with `logprobs: true`. The Metal/Q4 backend also refuses
   `logprobs: true` or any `top_logprobs` here — see "logprobs" below.
3. `model` matches the server's loaded model ID.
4. `messages` is non-empty.
5. The **last** message has role `"user"` (a Qwen ChatML constraint — the conversation must end on
   a user turn for the model to have something to respond to).
6. `max_tokens`/`max_completion_tokens`, `temperature`, `top_p` are all in range, then
   `top_logprobs` is checked against `logprobs` (0-20, requires `logprobs: true`).
7. Every message renders into ChatML (role + content-part checks).
8. The context check uses `prompt + max_completion_tokens <= max_context` when a total cap is
   supplied. With `max_tokens` alone, it uses `prompt + max_tokens + reasoning_budget + 1 <=
   max_context`, including one reserved delimiter token (#831).
9. `stop` parses into valid stop strings.

### Rejected requests — exact error shapes

Every error response uses this envelope, live-verified for all three status codes:

```json
{ "error": { "message": "...", "type": "invalid_request_error", "code": "...", "param": null } }
```

`type` is `"invalid_request_error"` for both 400 and 413 responses, `"server_error"` for 500.
`param` is always `null` today — no field ever populates it. Some real examples:

```
$ curl -s -w '\n%{http_code}\n' http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"hi"}],"stream":true,"logprobs":true}'
{"error":{"message":"logprobs is not supported together with stream: true","type":"invalid_request_error","code":"unsupported_feature","param":null}}
400
```

```
$ curl -s -w '\n%{http_code}\n' http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"hi"}],"n":2}'
{"error":{"message":"n > 1 is not supported","type":"invalid_request_error","code":"unsupported_feature","param":null}}
400
```

Malformed JSON (here, a syntax error — a missing `}`):

```
$ curl -s -w '\n%{http_code}\n' http://127.0.0.1:8080/v1/chat/completions \
    -d '{"model": "qwen3.5-0.8b", "messages": [ { "role": "user", "content": "hi" ] }'
{"error":{"message":"invalid JSON request body","type":"invalid_request_error","code":"invalid_request_body","param":null}}
400
```

The underlying parser error is logged server-side only
(`eprintln!("invalid request body: {}", ...)`) — it is deliberately never forwarded to the client.
For the malformed request above, the server's stderr shows:

```
invalid request body: Failed to parse the request body as JSON: messages[0].?: expected `,` or `}` at line 1 column 75
```

Note the literal backticks around `,` and `}` — that's serde_json's own error-message formatting,
not markdown. If you're debugging a malformed-request issue, check the server's stderr, not the
response body; the client only ever sees the generic `"invalid JSON request body"` message above.

A request body over 1 MiB gets HTTP 413, not 400:

```
$ curl -s -w '\n%{http_code}\n' http://127.0.0.1:8080/v1/chat/completions \
    --data-binary @big_payload.json
{"error":{"message":"request body exceeds 1 MiB limit","type":"invalid_request_error","code":"request_body_too_large","param":null}}
413
```

### `logprobs` — supported on the non-streaming path, CPU backend only

`"logprobs": true` is accepted on the non-streaming path (PR #620, issue #585): the response's
`choices[].logprobs` carries an OpenAI-shaped envelope (`content[].token`/`logprob`/`bytes` plus
`top_logprobs`), and `top_logprobs` is range-checked to `0..=20` and requires `logprobs: true` to
be set alongside it. `stream: true` combined with `logprobs: true` is still rejected with 400
`unsupported_feature` — streaming logprobs is out of scope.

This support has a real gap worth knowing about: it is wired into the plain CPU `generate()` /
`generate_streaming()` decode loop and the plain (non-cache-aware) Metal `generate_streaming()`,
but **not** into the cross-turn prefix-cache-aware Metal path
(`generate_streaming_with_prefix_cache_and_cancel`, see
[`docs/cross-turn-cache.md`](cross-turn-cache.md)) — and that cache-aware path is what the shared
Metal worker now uses for every text Metal-backed request, streaming or not — vision requests take
a separate `generate_multimodal_vision_with_cancel` path that never reaches it, see
[`docs/cross-turn-cache.md`](cross-turn-cache.md)
(`check_logprobs_not_set` in `crates/models/qwen35/src/model/qwen35/generation.rs` fails closed on it).
`logprobs: true` against a Qwen CPU (safetensors) server works as documented above. The Metal/Q4
provider refuses `logprobs: true` or any `top_logprobs` during request preparation, before
prompt tokenization or worker submission, with HTTP 400 `unsupported_feature` and the message
`"logprobs/top_logprobs are not supported by this server"`. Requests with absent or false
`logprobs` and no `top_logprobs` continue normally.

## `POST /v1/chat/completions` — streaming (SSE)

Set `"stream": true`. The response is `text/event-stream`, one JSON object per `data:` line,
matching OpenAI's chunk sequence exactly: a role chunk first, then one chunk per text delta, then
a finish chunk with an empty `delta: {}`, then the literal `data: [DONE]`.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.5-0.8b","messages":[{"role":"user","content":"Count to 3."}],"max_tokens":24,"temperature":0.0,"stream":true}'
```

Real captured output (trimmed):

```
data: {"id":"chatcmpl-1783130154-1","object":"chat.completion.chunk","created":1783130154,"model":"qwen3.5-0.8b","choices":[{"index":0,"delta":{"role":"assistant"}}]}

data: {"id":"chatcmpl-1783130154-1","object":"chat.completion.chunk","created":1783130154,"model":"qwen3.5-0.8b","choices":[{"index":0,"delta":{"content":"<think>"}}]}

data: {"id":"chatcmpl-1783130154-1","object":"chat.completion.chunk","created":1783130154,"model":"qwen3.5-0.8b","choices":[{"index":0,"delta":{"content":"Here"}}]}

... (one chunk per token) ...

data: {"id":"chatcmpl-1783130154-1","object":"chat.completion.chunk","created":1783130154,"model":"qwen3.5-0.8b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

On an Inkling 2 checkpoint the reasoning of the reply streams as chunks whose delta is
`{"reasoning_content":"..."}`, one per reasoning piece, after the role chunk and before the first
content chunk, in the order generated. A reply with no reasoning sends no such chunk. A client that
disconnects during the reasoning stops generation as it does during the content.

`ChunkDelta`'s `role`/`content`/`reasoning_content` fields are all
`#[serde(skip_serializing_if = "Option::is_none")]` — that's why the finish chunk's `delta`
serializes as the literal empty object `{}` rather than `{"role":null,"content":null}`. The connection also gets axum's default SSE keep-alive (a comment
ping if 15 seconds pass with no event), so a slow prefill before the first token won't look like a
dead connection to an intermediate proxy.

One caveat worth knowing before you build on this:

- **Disconnect-cancellation is implemented.** If the client disconnects mid-stream, generation
  stops early instead of running to the `max_tokens` cap (ADR-080 C2, issue #744): the handler
  builds a `cancel_pair()` (`lattice_serve::serve::cancel_pair`) whose receiver both backends
  poll before prefill, immediately after prefill, and at the top of every decode iteration; a
  `cancel_guard` is tied to the SSE stream's own lifetime, so the instant axum drops the response
  stream (client disconnect), the guard drops with it, flipping the receiver and stopping
  generation. This mirrors the `lattice_serve` daemon binary's own
  `CancelOnDrop`/`watch::channel` mechanism (PR #552/#606) — the two binaries no longer differ
  here.
- **Mid-stream generation failures are explicit.** If generation errors after emitting content,
  the server preserves those partial content chunks, then emits an OpenAI error envelope as an SSE
  `data:` payload (`type: "server_error"`, `code: "internal_error"`) followed by `[DONE]`. It does
  not emit a finish chunk, so `finish_reason: "stop"` remains reserved for genuine stop conditions.
  The specific engine error is logged server-side and is not exposed to the client.

## `POST /v1/embeddings`

Needs an embedding checkpoint. `--embedding-model <DIR>` loads one, and its `config.json` selects the kind:

| Checkpoint                                         | Input           | `pooling`                       |
| -------------------------------------------------- | --------------- | ------------------------------- |
| EmbeddingGemma 2 (`model_type` `embedding_gemma2`) | text            | the model's own, omit the field |
| a BERT-family model                                | text            | the model's own, omit the field |
| Qwen3-Embedding (0.6B or 4B)                       | text            | the model's own, omit the field |
| an unquantized Qwen3.5 vision-language model       | text and images | `mean_visual` or `last_token`   |

Without the flag, an unquantized vision-language checkpoint in `--model` serves the route too (see "Extra
memory when embeddings are enabled" below).

### A text model

```bash
lattice pull embeddinggemma-2
lattice serve --model <chat model dir> --embedding-model ~/.lattice/models/embeddinggemma-2

curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["task: search result | query: how do plants eat", "title: none | text: Plants make sugar from light."]}'
```

The response has the form shown below, with the embedding model's name in `model`. The texts are used as they are
sent, so the words that the model expects in front of a question or a passage belong in the request;
[the model list](models.md#embeddings) says which these are. Everything below about counts, limits and the order of
`data` holds here too. The differences:

- An image item answers 400 `vision_unsupported`, and a `pooling` field answers 400 `invalid_pooling`.
- An empty text answers 400 `invalid_input`.
- EmbeddingGemma 2 accepts up to 8,192 tokens, including the two wrapping tokens. On a Mac with
  Metal it prefers the GPU. When the GPU is busy, up to two CPU jobs can run alongside it.
  Count each text in blocks of 12 tokens, rounding each one up. A batch of at most nine blocks can use
  a free CPU slot. Examples include a single 108-token text and nine texts of 12 tokens each.
  Larger batches wait for their GPU turn. A failed GPU batch retries on CPU.
- Qwen3-Embedding pools the last token. Its window includes the end token and is the smallest of
  2,048 tokens, the tokenizer limit and the RoPE capacity. The server recognizes the 0.6B and 4B
  embedding configurations by their width, layer count and vocabulary size. A Qwen3 generation
  checkpoint is refused even in a directory named after an embedding model.

### A vision-language model

Text items, inline-image items, or a mixed batch of both in one request:

```bash
curl http://127.0.0.1:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["a plain string", {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}],
    "pooling": "mean_visual"
  }'
```

```json
{
  "object": "list",
  "data": [
    { "object": "embedding", "index": 0, "embedding": [0.0123, -0.0871, 0.0456, 0.0219] },
    { "object": "embedding", "index": 1, "embedding": [0.0342, -0.0158, 0.0904, -0.0027] }
  ],
  "model": "the-served-model-id",
  "usage": { "prompt_tokens": 3, "total_tokens": 3 }
}
```

(Truncated to 4 floats for readability; the real `embedding` vector length equals the checkpoint's
decoder hidden size.)

`input` also accepts a single plain string instead of an array. Notes on the fields:

- `pooling`: `"mean_visual"` (default) or `"last_token"`. Any other value is 400
  `invalid_pooling`.
- Image items use the exact same `{"type":"image_url","image_url":{"url":...}}` shape and inline
  data-URI parser chat's vision path uses — **remote `http(s)` image URLs are rejected** (400
  `unsupported_image_url_scheme`); only `data:image/...;base64,...` is accepted. Malformed,
  oversized, or wrong-format data URIs are 400 `invalid_image`.
- `embedding` vectors are already L2-normalized server-side; no client-side normalization is
  needed.
- `data[].index` matches the item's position in the request's `input` array regardless of
  processing order, so a mixed batch's response is caller-verifiable by index.
- `usage.prompt_tokens` counts the real decoder-scaffold token count each item processes: a text
  item's tokenized length, or — for an image item — the `vision_start` token, the checkpoint's
  per-image pad-token count (derived from the image's patch grid), the `vision_end` token, and the
  prompt text's tokenized length. Image cost is billed in tokens of the same scaffold the pooled
  vision path actually runs through, not a flat placeholder.
- Every item (text or image) whose scaffold token count would exceed the loaded checkpoint's
  context window is rejected before it reaches pooled prefill, with 400
  `context_length_exceeded` naming the item's index, its token count, and the limit — the same
  preflight chat's own context-window check performs, applied here per input item instead of per
  whole request.

Caps, all enforced before an item is processed:

| Cap                      | Value       |
| ------------------------ | ----------- |
| Per-image decoded bytes  | 48,000      |
| Per-image base64 payload | 64,000      |
| `input` array length     | 4,096 items |
| Tokens in all items      | 32,768      |
| Request body             | 1 MiB       |

Unlike chat, `/v1/embeddings` does not limit a request to one image — each `input` item is
embedded independently, so a batch of many images in one request is the expected use, bounded by
the 4,096-item cap above rather than a single-image rule.

If neither is loaded, every request to this route is rejected with 400 `vision_unsupported`. Restart
the server with one of the two to enable the route.

### Extra memory when embeddings are enabled

The embeddings loader opens the same `--model` directory the chat backend loaded, but independently
and in f16 (unquantized): it requires a non-quantized safetensors vision-language directory,
rejecting any directory containing a `quantize_index.json` (a Q4 checkpoint) and requiring
`config.json` to declare a `vision_config`. A Q4 chat directory cannot double as the embeddings
model, so whenever embeddings is enabled the chat backend serving that same directory is not Q4
either. This second f16 load of the separate embeddings weights sits on top of whatever the chat
backend already holds in memory, at roughly 2 bytes per checkpoint parameter, so expect resident
memory to grow by roughly that much. If the loaded model directory has no vision config, this extra
load is skipped entirely and only the chat backend stays resident.

## Resident LoRA adapters and per-request selection

Both servers expose `GET /v1/lora`, `POST /v1/lora/load`, and
`POST /v1/lora/unload`. These operations require the Metal backend;
`lattice serve` on CPU returns 400 `lora_unsupported_backend`.

Loading makes an adapter resident without changing generation. Supply a nonempty
`path` and optional nonempty `name` (defaults to the path). Other fields are
refused. The file is a PEFT or MLX LoRA safetensors export. Its alpha/rank scale
defaults to 1.0 when alpha metadata is absent.

Both binaries accept `--max-resident-adapters` (default **32**) and
`--max-resident-adapter-bytes` (default **536870912**, or 512 MiB). Each must be a
positive integer. These are per-server limits on the Metal resident registry.
A load that would exceed either limit returns HTTP 400
`lora_residency_limit_exceeded`, with the exhausted limit in the message.
Rejection preserves every resident identifier and the applied selection; no
adapter is evicted. Unload an adapter explicitly to reclaim its capacity.

The byte limit counts only tensor payload: the sum of
`(a.len() + b.len()) * size_of::<f32>()` over resident layers. It excludes module
name strings and struct overhead. This is **not a process-memory budget or an
OOM defence**. It does not bound model buffers, KV cache, recurrent state,
prefix state, transient scratch, other CPU allocations, or OS reserve. In
particular, parsing a load and materializing an applied mixture need additional
memory. The defaults are configurable engineering choices, not measured safe
thresholds for a particular machine or memory-pressure failure curve. If an
active sequence costs `S = r + o + k*T` bytes (per-sequence state `r`, overhead
`o`, and `k` bytes per token at mean context length `T`), reserving `R` bytes for
adapters consumes approximately `R / S` sequences of memory capacity; actual
concurrency also depends on the rest of the serving configuration.

Load is idempotent by the exact client-supplied `(name, path)` pair: repeated
loads return the existing identifier and consume no additional resident count
or payload budget, including when the registry is full. There is no independent
reference count: **one unload removes that identifier for all callers**.
Identity equality does not recognize alternate spellings of the same file path
or detect changed file contents at an unchanged path. To replace weights under
an existing identity, unload it first. The load route still reads and validates
the supplied file before submitting the command, even for a repeated identity.

Zero rank and nonfinite alpha are rejected during loading with HTTP 400. Finite
alpha equal to zero is valid: the adapter remains resident and selectable, with
a zero contribution rather than being silently removed from the mixture.

```bash
curl http://127.0.0.1:8080/v1/lora/load \
  -H 'Content-Type: application/json' \
  -d '{"path":"/path/to/adapter.safetensors","name":"technical"}'
```

```json
{
  "object": "lora.adapter",
  "status": "loaded",
  "id": 0,
  "name": "technical",
  "path": "/path/to/adapter.safetensors",
  "rank": 8,
  "layers": 24
}
```

Identifiers start at zero and are never reused within a worker lifetime, even
after unload. Restarting the server creates a new registry. `layers` counts
projection records, not transformer blocks. Multiple adapters may be resident.

Select adapters on either streaming or non-streaming `/v1/chat/completions`:

```json
{
  "model": "your-served-model",
  "messages": [{ "role": "user", "content": "Explain this algorithm" }],
  "lora": [{ "id": 0, "scale": 0.5 }, { "id": 1, "scale": 1.0 }]
}
```

The `lora` field has three distinct states, and omitting it is not the same as
sending an empty array:

| `lora`            | Meaning                                                                                                                                                                             |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| omitted           | Let the server choose, once routing is available. Until then, and on any server without routing enabled, this selects the base model — which is what omitting the field does today. |
| `[]`              | The base model, pinned. Never routed, whatever the server's routing configuration.                                                                                                  |
| a non-empty array | Exactly those adapters, in order. Never routed.                                                                                                                                     |

Send `"lora": []` rather than omitting the field if you require the base model
and want that to keep holding when the server you talk to later enables routing.
Both spellings select the base model on every server shipping today, so adopting
`[]` now costs nothing and is not a behaviour change.

Each scale multiplies that adapter's alpha/rank scale;
scales are not normalized and may be negative or zero. Nonfinite scales and
unknown identifiers return 400; a missing-id message names the identifier.
Each identifier may appear only once. A repeated identifier returns 400
`lora_duplicate_adapter_id` with a message naming that identifier, even when
the repeated entries use different scales.
The worker validates again after dequeue, so an intervening unload cannot
silently redirect a request to different weights. A blend incompatible with the
model or exceeding the engine's blend limits returns `lora_apply_failed`.

The worker caches one applied mixture. Identical ordered id/scale vectors reuse
the blend and GPU upload; a different vector replaces it. Order is significant
because changing the concatenated rank order can change floating-point
reductions. Base selection clears an applied mixture. The existing engine
load/unload invalidates retained prefix state when
the applied identity changes. An upload failure leaves base active and the failed
selection is retried on the next request, never mistaken for a cache hit.

`GET /v1/lora` reads a metadata snapshot without waiting behind generations:

```json
{
  "adapters": [
    { "id": 0, "name": "technical", "path": "/path/to/adapter.safetensors", "rank": 8, "layers": 24 }
  ],
  "applied": [{ "id": 0, "scale": 1.0 }],
  "router": {
    "enabled": true,
    "version": "7:1f9fbd2587812a3e",
    "pinned": false,
    "embedder": "qwen3.5-0.8b",
    "adapter_names": ["technical"],
    "routable": true,
    "missing": [],
    "unexpected": [],
    "duplicate_trained": null,
    "duplicate_resident": null,
    "blend_refusal": null
  }
}
```

`router` describes the routing gate and is additive: `adapters` and `applied`
keep their shapes and positions. Without `--router-state` the server has no
gate and reports `{ "enabled": false }` alone; a request that omits `lora` then
selects the base model, which is the behaviour a server without the flag has
always had.

`version` is a monotonic counter and a content-hash prefix, so it changes
whenever the gate or the adapter-name list does. `pinned` says whether
`--router-pin <version>` selected that version or whether it is simply the
highest one present. The two are worth distinguishing because the version
number alone cannot: a pinned server and an unpinned one report the same number
until the next refit lands, and by then the unpinned one has already moved.

`embedder` is the embedding model this process loaded: the
`--embedding-model` directory's basename, or `--embedding-model-id` when given.
Startup refuses a gate trained on a different embedder, so this is the identity
the gate was checked against.

`adapter_names` lists the adapters the gate was trained on, in the gate's
column order. The remaining fields compare that list with the adapters resident
right now:

- `missing`: trained names that are not resident.
- `unexpected`: resident names the gate was not trained on.
- `duplicate_trained`: a name the gate's trained list holds twice, so its
  columns cannot be told apart, or `null`.
- `duplicate_resident`: a name resident twice, so it no longer identifies one
  adapter, or `null`.
- `blend_refusal`: why blending the FULL resident set would refuse at
  execution, or `null` when it would not. A routed request applies every
  resident adapter, so this is computed over that same set: the summed rank
  for one layer and module projection exceeding the shared budget, the
  aggregate blend size exceeding its budget, or two adapters disagreeing on a
  projection's input or output width. Computed by the same check the blend
  itself runs (issue #1735), so this field and a `400 lora_apply_failed`
  response can never disagree.

`routable` is `true` only when both lists are empty, both duplicates are
`null`, and `blend_refusal` is `null`. It is computed by the same checks a
chat request runs. A request that omits `lora` while a name check fails is
refused with `router_adapter_set_mismatch` before routing. When only
`blend_refusal` is set, the request is routed and then fails when the blend
executes, with `400 lora_apply_failed`. Loading or
unloading an adapter changes the answer, and this endpoint shows the change
before the next request does.

Unload requires an id. Unknown ids are refused; unloading an adapter used by the
applied mixture clears that mixture, while other resident adapters remain.

```bash
curl http://127.0.0.1:8080/v1/lora/unload \
  -H 'Content-Type: application/json' -d '{"id":0}'
```

```json
{ "object": "lora.adapter", "status": "unloaded", "id": 0 }
```

Control commands take effect between whole generation jobs, never mid-decode.
The metadata index is published only after the worker changes state. A second
control command in flight returns 503 `server_busy`. A missing file is 400
`lora_adapter_not_found`; parsing or residency validation failure is 400
`lora_load_failed`. Worker unavailability returns 503; after losing a control
reply, inspect the list before retrying because the command may have completed.
Adapters with skipped factor tensors for unsupported modules are refused with
`lora_load_failed` and the skipped tensor names.

These routes have the same unauthenticated local-service boundary as the rest of
the API. The load path is opened by the server process; use loopback or an
authenticating proxy when exposing the service.

## Context window and token-budget limits

`lattice serve` limits `max_tokens` to 4096 on both backends. A larger reply request fails with

```
{"error":{"message":"max_tokens 8000 exceeds server limit 4096","type":"invalid_request_error","code":"max_tokens_exceeds_limit","param":null}}
```

The Qwen3.5 `--max-context` option previously applied only to CPU. It now also sets the Q4/Metal
window. Check existing launch scripts before upgrading. Metal allocates KV for the window at startup.

Use `lattice serve --max-context 16384` for a 16384-token window shared by the prompt and generation.
The default is 4096 on Q4/Metal and 32768 on CPU. Both use the smaller of the chosen window and the
model's `max_position_embeddings`. Metal prints the effective size to stderr. The reply limit stays
at 4096. `chat_metal` accepts the same option and has the same Metal default.

Allow room for the complete rendered prompt, `max_tokens`, `reasoning_budget` and delimiter tokens.
The server returns HTTP 400 when their sum exceeds the window.

```
{"error":{"message":"prompt (X tokens) plus max_tokens (Y) plus reasoning_budget (R) exceeds model context window (Z): N tokens required","type":"invalid_request_error","code":"context_length_exceeded","param":null}}
```

`R` is `0` when the request didn't set `reasoning_budget` — the message always names it, even for
requests that never touched the field.

When `max_completion_tokens` is supplied, context admission instead checks the rendered prompt plus
the total cap, without adding a separate reasoning or delimiter allowance. An overflow is reported
with `context_length_exceeded` and names `max_completion_tokens`.

The standalone `lattice_serve` daemon serves Qwen checkpoints with a 32768-token context window by
default, or the model's `max_position_embeddings` when that is smaller. Its Metal worker allocates
the KV cache for the whole window at startup, so serving the full 262144-token window of
Qwen3.5 would reserve several GiB before the first request. Pass `--max-context <N>` to choose the
window; a value above the model's own window is reduced to it. The startup line names the served
window and where it came from, for example
`ready (context=32768, from default cap, raise with --max-context)`. The clamp on `max_tokens`, the
tokenizer limit and the `context_length_exceeded` threshold all use that one value. Gemma 4
checkpoints keep their model window and refuse `--max-context`.

## A realistic multi-turn example

The server is stateless per request — there is no session/conversation ID — so every request must
carry the full conversation history in `messages`. That doesn't mean every request re-prefills that
history from scratch: on a Metal/Q4-backed server, a text request that safely extends the previous
turn reuses the retained KV/GDN prefix via `generate_streaming_with_prefix_cache_and_cancel`
(called from `crates/serve/src/serving_runtime/qwen_metal.rs`) instead of a full re-prefill; a
vision-classified request always takes the separate `generate_multimodal_vision_with_cancel` path
(also called from `crates/serve/src/serving_runtime/qwen_metal.rs`) and never participates in that cache. The CPU
(safetensors) backend has no such cache and always re-prefills the full history. See
[`docs/cross-turn-cache.md`](cross-turn-cache.md) for what counts as a safe extension:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.5-0.8b",
    "messages": [
      {"role": "system", "content": "You are a terse assistant. Answer in one sentence."},
      {"role": "user", "content": "What is the capital of France?"},
      {"role": "assistant", "content": "<think>\n\n</think>\n\nThe capital of France is Paris."},
      {"role": "user", "content": "And its population?"}
    ],
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

Feeding a prior assistant turn's `<think>...</think>` block back in as history is fine. The
server renders history as the checkpoint's chat template does: an assistant turn before the
last user message keeps only the text after `</think>`, and an assistant turn after the last
user message keeps its reasoning as `<think>\n{reasoning}\n</think>\n\n` before the answer.
Every message's content is trimmed of leading and trailing whitespace. There is no requirement
to strip reasoning blocks between turns. A `reasoning_content` field on a request message is
not read; reasoning is taken only from a `<think>...</think>` block in `content`.

## Summary

- `lattice serve` (not the separate `lattice_serve` binary) is the OpenAI-compatible server this
  document covers: `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
  `POST /v1/embeddings` (see above; that one needs an embedding checkpoint at startup), and
  `GET /v1/lora`, `POST /v1/lora/load` / `POST /v1/lora/unload` (Metal backend only), plus
  `POST /v1/messages`, the two `/v1/router` routes and, for decision checkpoints,
  `POST /v1/systemone`.
  The standalone `lattice_serve` binary also carries a `POST /v1/embeddings` route (issue #584),
  through a separately loaded `--embedding-model` -- see the "Both binaries also have
  a `POST /v1/embeddings` route" note above and [`docs/capability-matrix.md`](capability-matrix.md).
- Non-streaming and streaming (SSE) both work.
- Every error is the OpenAI error envelope shape (`error.message`/`type`/`code`/`param`), with
  `code` distinguishing specific failure reasons; malformed-JSON parser detail and internal
  generation failures are logged server-side only, never returned to the client.
- `logprobs` is supported non-streaming-only (PR #620); the Qwen CPU backend returns real
  per-token log probabilities. The Metal/Q4 backend returns HTTP 400 `unsupported_feature` before
  worker submission because its cross-turn-cache-aware generation path does not implement it —
  see "logprobs" above.
- `max_tokens` is hard-capped at 4096 server-wide. The total context is the window chosen with
  `--max-context`, 4096 by default on Metal/Q4, and never more than the model's own maximum.
- The Metal/Q4 backend has cross-turn KV/GDN prefix caching and a bounded pending-job admission
  cap (`server_busy`, HTTP 503, at 32 outstanding jobs by default, configurable via
  `--max-pending`); the CPU backend has a bounded admission cap of its own, shared by chat
  generations and `/v1/systemone` scoring (`server_busy`, HTTP 503, default 2, configurable via
  `--max-cpu-requests`, earlier `--max-cpu-generations`, which still parses); both binaries now
  support client-disconnect cancellation on the streaming path.
