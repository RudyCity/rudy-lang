# `rudy serve` — HTTP Serving Architecture & Hardening (P2-4)

This document describes how `rudy serve` renders responses, the limits it
enforces, and how its robustness is verified. It is the reference for the
P2-4 hardening work; the code in `src/ai/ai_serving.c` is the source of
truth and this document follows it (doc-wins rule, like `docs/opcodes.md`).

## Quick start

```
rudy serve models/qwen2.5-0.5b-instruct-q4_k_m.gguf --port 8000 --host 127.0.0.1
```

Useful flags: `--port`, `--host`, `--model-name`/`--alias`, `--gpu-layers`,
`--ctx`, `--threads`, `--api-key` (Bearer auth, timing-safe compare),
`--rate-limit <rpm>`, `--no-think`, `--models <registry.json>` (multi-model,
up to 8 entries routed by the request's `"model"` field).

## Endpoints

| Method | Path                                    | Notes                              |
|--------|-----------------------------------------|------------------------------------|
| GET    | `/health`, `/v1/health`                 | status/version/model count/uptime  |
| GET    | `/v1/models`, `/models`                 | registry listing or single model   |
| GET    | `/v1/models/{id}`, `/models/{id}`       | single model metadata; 404 `model_not_found` for an unknown id |
| POST   | `/v1/chat/completions`, `/chat/completions` | JSON and SSE (`stream: true`)  |
| POST   | `/v1/completions`, `/completions`       | JSON and SSE (`stream: true`)      |
| POST   | `/v1/embeddings`, `/embeddings`         | single string or array of strings  |
| OPTIONS| `*`                                     | CORS preflight (204)               |

## Legacy completions: streaming and sampling (`/v1/completions`)

The legacy text-completion endpoint accepts the same request fields as the chat
endpoint and, since this change, streams real tokens instead of buffering the
whole completion.

**Non-streaming (default).** One JSON object per `n` choice:

```json
{"id":"cmpl-...","object":"text_completion","created":1690000000,"model":"qwen2.5",
 "choices":[{"text":"...","index":0,"logprobs":null,"finish_reason":"stop"}],
 "usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46}}
```

`finish_reason` is `"stop"` (EOG token or a matched stop sequence) or `"length"`
(the `max_tokens` budget was exhausted). `compTokens` in the response comes from
the real generated-token counter, not a `chars/4` estimate.

**Streaming (`"stream": true`).** `Content-Type: text/event-stream`, one
`text_completion` chunk per token piece, then a final chunk with an empty text
and the real `finish_reason`, an optional usage chunk, and `data: [DONE]`:

```
data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"...","choices":[{"text":"Hello","index":0,"logprobs":null,"finish_reason":null}]}
...
data: {"id":"cmpl-...","object":"text_completion","created":...,"model":"...","choices":[{"text":"","index":0,"logprobs":null,"finish_reason":"stop"}]}
data: {"id":"cmpl-...","object":"text_completion","choices":[],"usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46}}
data: [DONE]
```

The usage chunk appears only with `"stream_options": {"include_usage": true}`.
The `stop` list is enforced by a streaming filter: the server holds back any
suffix that is still a proper prefix of a stop sequence and drops the matched
text (the engine's streaming entry point ignores the stop list, so this is done
in `src/ai/ai_serving.c`).

**Sampling parameters** (accepted by both completion endpoints; the chat endpoint
honours the sampler ones too):

| Field | Meaning |
|---|---|
| `max_tokens` | generation budget (default 256 for completions, 2048 for chat) |
| `temperature` | `0` selects the engine's greedy path |
| `top_p` | nucleus sampling (default 0.9) |
| `top_k` | per-request top-k cut; `0`/absent keeps the server's value |
| `min_p` | per-request min-p cut; `0`/absent keeps the server's value |
| `repeat_penalty` | Rudy extension: per-request repetition penalty (`>1` penalises repeats) |
| `seed` | fixes the sampler RNG for reproducible output; each `n` choice uses `seed + index` |
| `presence_penalty`, `frequency_penalty` | OpenAI penalties, applied when the llama.cpp sampler hooks are available |
| `stop` | string or array of up to 4 strings (256 bytes each), never returned |
| `n` | 1–8 choices, each generated for real (non-streaming only) |
| `echo` | prepend the prompt to each choice's text |
| `stream_options.include_usage` | emit the final usage chunk in streaming mode |

**Honest refusals (400 `invalid_request_error`)** instead of silently ignoring a
field that changes the response contract:

* `logprobs` with a value above 0 — this server has no log-probability path.
* `stream: true` combined with `n > 1` — one choice per streamed response.
* `suffix` (fill-in-the-middle) — prompt rewriting is not implemented.

`"logprobs": null` is treated as "not requested", which is what several OpenAI
SDKs send.

## The shared JSON response builder

Every HTTP response (success or error) is rendered by one growable buffer,
`JsonBuf` in `src/ai/ai_serving.c`. It generalizes the two-pass
exact-length rendering pattern that fixed the historical `/v1/embeddings`
buffer bugs into a single implementation:

- **Every append measures first** (`vsnprintf(NULL, 0, ...)` — the
  two-pass pattern) **and then writes into a buffer grown to fit**, so
  truncation is structurally impossible. There are no fixed stack buffers
  anywhere in the response path.
- **`jbAppendJsonString`** escapes fully (quotes, backslashes, control
  characters as `\uXXXX`) and grows instead of truncating — the output is
  always a complete, valid JSON string no matter what the input contains.
- **`jbAppendJsonDouble`** sanitizes non-finite values: `nan`/`inf` have
  no JSON literal, so they render as `null` instead of emitting invalid
  JSON that would crash strict clients. (Embedding vectors additionally
  map non-finite entries to `0.0` before serialization — a deliberate
  OpenAI-parity contract: vectors stay numeric arrays.)
- **OOM is sticky and safe**: a failed allocation flips `b->oom` and every
  later append becomes a no-op; the request still receives a structured
  500 error envelope instead of a silent hang.

Historical bug class this makes impossible: silent truncation
(`char err[192]`, `escArgs[4096]`, `promptBuf[8192]`), raw interpolation
of request-derived text into JSON (the old model-not-found envelope could
emit invalid JSON when the model name contained `"` or `\`), and invalid
`nan`/`inf` literals in numeric output.

## Structured error envelopes

All failures share `sendAiHttpError()` with the OpenAI-compatible shape:

```json
{"error":{"message":"...","type":"invalid_request_error|server_error","param":null,"code":"..."}}
```

Message, type and code are JSON-escaped by the builder. Known `code`
values produced by the server:

| HTTP | code               | Meaning                                            |
|------|--------------------|----------------------------------------------------|
| 400  | `incomplete_body`  | client disconnected before the declared body length arrived |
| 404  | `model_not_found`  | unknown model name                                 |
| 413  | `body_size_limit`  | declared body exceeds 16 MB                        |
| 413  | `input_too_long`   | an embeddings input exceeds 8192 chars (see below) |
| 500  | (null)             | out of memory while rendering                      |

## Request limits and timeouts

- **Body size limit**: requests declaring `Content-Length` above
  `SERVE_MAX_BODY_BYTES` (16 MB) are refused with `413 body_size_limit`
  before the body is read.
- **Receive buffer growth**: bodies between the initial 512 KB receive
  buffer and the limit make the buffer grow (realloc) so the body arrives
  whole. Historical bug fixed here: bodies larger than the initial buffer
  used to be silently truncated mid-JSON and parsed anyway; additionally,
  the body pointer is re-derived from the current buffer after growth
  (a realloc would otherwise leave it dangling — use-after-free).
- **Incomplete bodies**: if the client disconnects before delivering the
  declared body, the server answers `400 incomplete_body` instead of
  parsing a half-body.
- **Socket timeouts**: 60 s read and write timeouts on every accepted
  connection — Windows (`SO_RCVTIMEO`/`SO_SNDTIMEO` DWORD) and, since
  P2-4, POSIX (`struct timeval`) alike.
- **Embeddings input cap**: `llamaContextEmbeddings` decodes the whole
  input in ONE llama batch; inputs beyond the batch capacity abort the
  process (`GGML_ASSERT(n_tokens_all <= cparams.n_batch)` → SIGABRT).
  Each input is therefore capped at `SERVE_MAX_INPUT_CHARS` (8192 chars
  ≈ 2048 tokens, the llama.cpp default batch size) and larger inputs are
  refused with `413 input_too_long` — the server stays alive.
- **Auth & rate limit**: optional Bearer token (timing-safe compare) and
  requests-per-minute limiting were already in place (SEC-11/SEC-15) and
  are unchanged.

## Graceful shutdown

Ctrl-C sets a flag, closes the listen socket and removes any ephemeral
bridge files (MLX/SafeTensors/ONNX conversions) created at startup.

A hard kill (`SIGKILL`, Windows `TerminateProcess`, power loss) cannot run that
cleanup, and the serving bridge is hundreds of megabytes per kill. The next
`rudy serve` therefore sweeps the model's directory for leftover
`<model>.serve_tmp_<pid>_...{.rmdl,.gguf}` files whose PID is no longer alive
and removes them before reserving a new bridge. Files owned by a live process
are kept — a second server on the same model is never disturbed — and only
plain regular files match; the helper never deletes by pattern alone.

## Verification

`tools/dev/verify_p2_4_serving.py` starts the freshly built engine with
the local qwen model and runs a 10-test chaos battery:

1. `/health` and `/v1/models` return valid JSON.
2. Small embeddings return a numeric, finite vector.
3. A 600 KB embeddings body is delivered whole (receive buffer grows) and
   the oversized input is refused with `413 input_too_long` — no crash.
4. A 17 MB declared body gets `413 body_size_limit`.
5. A half-sent body (client sends 1 KB of 50 KB, then half-closes) gets
   `400 incomplete_body`.
6. A model name containing `"` and `\` produces a 404 envelope that is
   still valid JSON (regression for raw interpolation).
7. Chat completion (non-stream) returns choices/usage.
8. Mid-stream client disconnect is survived; the server stays healthy
   and consistent afterwards.

Run it after any change to the serving path:

```
cmake --build build --config Release --target rudy
python tools/dev/verify_p2_4_serving.py
```

`tools/dev/verify_serving_completions.py` is the companion gate for the legacy
completions endpoint: it starts `rudy serve` on a private port and asserts the
JSON and SSE envelopes, `finish_reason` semantics, `stop` enforcement,
`stream_options.include_usage`, `n` choices, seeded/greedy determinism, and the
honest 400s for `logprobs`/`stream+n>1`. Evidence lands in
`build/reports/serving_completions/`.

```
python tools/dev/verify_serving_completions.py
```

`tools/dev/verify_openai_sdk.py` is the client-side gate: it drives the same
server with the official `openai` Python SDK (2.x) and asserts that
`models.list`, `embeddings.create`, buffered and streamed completions (with
`stream_options.include_usage`), `n`, `stop`, chat completions (buffered and
streamed) and the `logprobs`/`stream+n>1` refusals all parse in the SDK's own
typed models — the server is not adapted to the client, the client reads the
envelopes as shipped. Evidence lands in `build/reports/openai_sdk/`.

```
python tools/dev/verify_openai_sdk.py
```

`tools/dev/verify_serving_formats.py` runs one battery against both native
containers: it converts the repository's local GGUF to RMDL with the built
engine, then serves the `.gguf` and the `.rmdl` on separate ports and checks
`/v1/models`, buffered and streamed completions (including the usage chunk),
buffered and streamed chat, embeddings and `stop` enforcement on each. That is
the "load → serve → stream → embeddings" path for both formats in one run;
evidence lands in `build/reports/serving_formats/`.

```
python tools/dev/verify_serving_formats.py
```

Serving an `.rmdl` synthesizes an ephemeral GGUF bridge (Q8_0) and reuses the
companion GGUF tokenizer metadata, so the decoded text can differ from the
same weights served at their original Q4_K_M precision. The gate therefore
checks structure and semantics per format and prints the texts side by side
as information, not as an equality assertion.

**Verification prerequisites.** These gates start the built engine against the
local GGUF, so the native backend has to be available: `llama.dll` plus the
`ggml*.dll` plugins beside `build/Release/rudy.exe`, or `RUDY_LLAMA_DLL` set to
an absolute path. Without a driver the server falls back to the pure-C GGUF
engine, which emits no tokens for this model; both gates then exit 3 with a
`[BLOCKED]` explanation instead of reporting misleading failures.

## Known limitations (deliberate, bounded)

- Tool-call extraction (`parseToolCallFromOutput`) uses bounded internal
  buffers (2048-byte argument payload, 256-byte parameter values); longer
  tool arguments are truncated at extraction, not at serialization.
- Chat prompts are assembled into a bounded 128 KB ChatML buffer; longer
  message histories are truncated at extraction time. Note the llama
  single-batch constraint applies to generation batching too — keep
  prompts within the model context for correct results.
- Non-finite sampling parameters (`temperature: NaN`) fall through
  `jsonExtractNumber`'s `strtod` and are passed to the engine; they are
  never serialized into responses.
- Legacy `/v1/completions` streams SSE with `"stream": true` and accepts the
  full sampling field set above. It does **not** implement `logprobs`, `suffix`
  or streaming with `n > 1`; those are refused with a 400 rather than ignored.
- `presence_penalty`, `frequency_penalty` and `seed` require the llama.cpp
  C-ABI sampler hooks (`sampler_init_penalties`/`sampler_init_dist`). On a build
  without the native driver (pure-C engine) those values cannot be applied and
  the server falls back to the engine's own sampler chain; `temperature`,
  `top_p`, `top_k`, `min_p` and `repeat_penalty` still apply through the context.
- A streaming completion can only report `finish_reason` after the fact: the
  final chunk carries `stop` or `length`, but no earlier chunk can know.
