# Serving, quantization and tri-benchmark gates

These gates close the agent-actionable legs of GRAND_PLAN priority D
(*Close P2 serve/release/quantization gates*): HTTP parser fuzz for
`rudy serve`, every advertised `.rmdl` serving precision end-to-end, and a
repeatable tri-benchmark with a committed report. They complement the
P2-4 acceptance battery in `tools/dev/verify_p2_4_serving.py` (health,
models, embeddings, oversize 413, incomplete-body 400, JSON-injection
envelope, chat stream disconnect), which stays the canonical serve
chaos test; this document describes the three gates added by Task 52.

## 1. Serve parser fuzz - `tools/dev/fuzz_serve_parser.py`

Drives a live `rudy serve` process with a fixed, seeded corpus of
adversarial HTTP traffic: malformed request lines (bad version, lowercase
method, CR-only or LF-only terminators), hostile headers (null bytes,
64 KB single header, 500-header flood, non-numeric and negative
`Content-Length`, duplicate `Content-Length`), truncated and declared-
oversized bodies, chunked-transfer claims, path traversal, absolute-form
URIs, and a pseudo-random byte phase driven by a fixed seed
(`SEED = 20261028`) so every run is byte-for-byte reproducible.

Pass criteria: the server process never exits, every batch of 20 requests
is followed by a `200 /health` answer, no single request blocks past the
per-request deadline, and `/v1/models` still answers after the full
battery. Evidence lands in
`build/reports/serve_fuzz/serve_fuzz_<UTC>.json` with the full status-code
distribution and any hang markers.

```
python tools/dev/fuzz_serve_parser.py            # uses build/Release/rudy.exe
```

## 2. Multi-dtype serving - `tools/dev/verify_p2_7_quant_serving.py`

Converts the local GGUF once (`rudy convert`), then produces every
advertised `.rmdl` precision with `rudy compress-model --quant`:
`int4` (q4_0), `int8` (q8_0), `bf16` and `fp32`. Each artifact (plus the
original GGUF as control) is served and must pass: healthy load,
`/v1/models` listing, `/v1/embeddings` returning finite floats of a
consistent dimension, and a streaming chat completion that yields SSE
`data:` chunks ending in `[DONE]`.

```
python tools/dev/verify_p2_7_quant_serving.py    # add --keep to inspect artifacts
```

Evidence: `build/reports/quant_serving/quant_serving_<UTC>.json` plus a
human-readable `latest.md` table (size, load time, embedding dimension,
stream chunk count per dtype). Converted artifacts are deleted after the
run; the evidence is the report, not the files.

## 3. Tri-benchmark - `tools/dev/run_tri_benchmark.py`

The historical tri-benchmark lineage (GGUF vs RMDL vs exported GGUF) made
repeatable: converts the GGUF to native RMDL and back to an exported
q4_0 GGUF, then measures each format for file size, load-to-healthy time,
mean embedding latency over eight fixed prompts, and median chat
throughput over three completions (server-reported
`usage.completion_tokens` divided by wall time, no stdout counting).

```
python tools/dev/run_tri_benchmark.py
```

It overwrites `benchmarks/benchmark_report_tri_qwen25_05b.md` with the
dated measurement, hardware tag, methodology and honest caveats, and
drops full JSON evidence in `build/reports/tri_bench/`. The committed
artifact is the method plus a dated measurement; single-machine numbers
vary run to run and the report says so.

## Relation to GRAND_PLAN

| GRAND_PLAN acceptance line | Gate |
|---|---|
| "HTTP disconnect/oversize/parser fuzz" | P2-4 battery (disconnect/oversize) + gate 1 (parser fuzz) |
| "multi-dtype load->serve->stream->embeddings" | gate 2 |
| "repeatable published tri-benchmark" | gate 3 |

All three gates are stdlib-only Python, run against a freshly built
`build/Release/rudy.exe`, and leave the repository tree unchanged
(evidence under gitignored `build/reports/`, the tri-benchmark Markdown
report being the single committed artifact).
