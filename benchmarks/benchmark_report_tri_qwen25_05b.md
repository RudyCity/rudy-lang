# Tri-benchmark: GGUF vs RMDL vs exported GGUF (qwen2.5-0.5b)

Measured 2026-10-28T05:46:17Z on `Microsoft Windows [Version 10.0.26300.9711] / AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD`, single run, `rudy serve --ctx 512`,
median of 3 chat completions (max_tokens=48), 8 fixed embedding prompts.
Reproduce with: `python tools/dev/run_tri_benchmark.py`.

| format | size MB | load s | embed avg ms | tok/s (median) |
|---|---|---|---|---|
| gguf-q4_k_m | 468.64 | 16.29 | 149.22 | 135.25 |
| rmdl-native | 478.79 | 9.61 | 35.1 | 75.02 |
| gguf-from-rmdl | 343.95 | 2.02 | 35.12 | 110.86 |

Honest caveats: throughput is derived from `usage.completion_tokens`
over wall time (server-reported tokens, not stdout counting); the
exported GGUF leg re-quantizes to q4_0 by design; numbers are
single-machine and vary run to run - the committed artifact is the
method and this dated measurement, not a universal constant.
