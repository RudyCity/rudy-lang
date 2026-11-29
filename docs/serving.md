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
| POST   | `/v1/completions`, `/completions`       | legacy text completion             |
| POST   | `/v1/embeddings`, `/embeddings`         | single string or array of strings  |
| OPTIONS| `*`                                     | CORS preflight (204)               |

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
- Legacy `/v1/completions` always answers with a non-stream JSON
  `text_completion`; `"stream": true` is ignored there (SSE is supported on
  `/v1/chat/completions` only).
- Sampling covers `max_tokens`, `temperature` and `top_p`. `stop`, `n`,
  presence/frequency penalties, `seed` and `logprobs` are accepted but not
  applied.
