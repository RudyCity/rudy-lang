# Rudy Lang — Q6_K persistent model and fair queue pilot on Instabox

Date: 2026-11-02 (Asia/Jakarta).
Project: G:/project/rudy-lang, master.
Instance: existing smart-seller-vision-01, Linux, 4 effective CPUs, about 8 GiB RAM.
Verdict: SCOPED PASS. This is a local POSIX CLI pilot, NOT a production HTTP service.

## Implementation

tools/ai/lfm3_posix_persistent_queue.c loads one authentic LiquidAI LFM3-1.7B-Q6_K GGUF descriptor, loads its tokenizer once, and allocates one private F32 causal KV/ShortConv session with a maximum 256-token context and approximately 12,302,396-byte checked cache admission. The process accepts lines in the form tenant-ID TAB user text, and FLUSH processes the queued batch without unloading the GGUF. Another FLUSH in the same process continues with the same loaded weights. QUIT exits only with an empty queue.

Admission is bounded: at most 12 total queued jobs, 4 tenants, 4 jobs per tenant, 24 ASCII bytes for an untrusted tenant label, 256 bytes user text, and up to 8 greedy output tokens. Invalid/control-containing lines, oversized queues, malformed tenant names and unflushed requests are rejected. Fair ordering is tenant round-robin within each accepted batch, preserving FIFO per tenant. The runner is single-threaded and serial, rather than an independent authentication/CPU-quota scheduler. Each request resets and checks the private session; after each batch it resets again. No per-user text is printed in the result logs.

A separate strict GCC compilation of the runner source passed with -O3 -std=c11 -Wall -Wextra -Werror; existing native sources were linked with regular POSIX feature flags because unrelated older code has warnings under -Werror. The checked-in tools/ai/instabox-probes/q6_persistent_queue.sh rebuilds and executes deterministic no-model tests without modifying CMake. The companion tools/ai/lfm3_persistent_queue_contract.py prints: PASS bounded queue fair round-robin, repeated flush, 10 negative admissions. These tests were actually run on the same Instabox.

## Four-request authentic model test

Original Q6_K file was previously authenticated on this host against official Hugging Face LFS SHA256 54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6; file size 1,427,638,304 bytes.

Workload: 21-token original Indonesian math prompt, 1 greedy output token, two synthetic tenants, RUDY_LFM3_MATVEC_WORKERS=2, nice=12. Logs and JSON are stored under /data/workspace/rudy-lfm3-r8e12-20261102/ .

| Served | Tenant | Admission ordinal | Inference seconds |
|---|---|---:|---:|
| 1 | tenant_a | 0 | 27.148 |
| 2 | tenant_b | 2 | 19.140 |
| 3 | tenant_a | 1 | 19.254 |
| 4 | tenant_b | 3 | 19.403 |

All four outputs were first greedy ID 24359, matching the prior independent Q6_K oracle. The actual process exit record contains 0. Only ONE model load was observed, at 0.563 seconds, and ZERO reloads between the four requests. The native runner peak process RSS was 1,421.49 MiB. The separate LFM3-VL-2B Smart Seller server stayed active and its local health endpoint returned HTTP 200 during and after. These are synthetic local CLI requests; HTTP 200 health does not prove customer-facing API p95 was unaffected.

A second real test processed tenant_a in one FLUSH and tenant_b in a second FLUSH within the same process. Its completed output had both tokens 24359, two successful BATCH_OK reports, EXIT_OK served=2 model_loads=1, startup 0.134 seconds and peak RSS 1,421.63 MiB. Its shell wrapper recorded a literal dollar-question-mark instead of a numeric exit status, so a separate process exit=0 for this second test is NOT claimed.

Structured audit evidence copied from the real host: docs/audits/2026-11-02-rudy-lfm3-instabox-persistent-queue-four-request.json . Full raw logs remain on Instabox. No GGUF weights, browser state, SSH keys or credentials are in Git.

## Remaining gates

The tenant labels are not authenticated; they are local synthetic labels for an offline research runner. This is NOT a networked service, independently safe multi-tenant queue, long-lived session streaming, prompt caching, or production deployment. Four requests and one second-batch test cannot establish reliable p95 or multi-user fairness. The observed 19–27 second first-token latencies at two workers are not acceptable for many interactive SaaS workloads.

Next steps: trusted tenant identity binding, request deadlines and cancellation, actual API gateway and supervisor, guarded memory/CPU admission, per-tenant fair queues with asynchronous arrivals, real 2–8 client load, prompt reuse/continuous batching, production API p50/p95 and crash/OOM tests. LFM Open License v1.0 commercial qualification remains necessary.

No new worktree, production service stop/restart, reset/stash/clean or push. Concurrent Python 3.15.2 and paged KV edits excluded from this scoped change.
