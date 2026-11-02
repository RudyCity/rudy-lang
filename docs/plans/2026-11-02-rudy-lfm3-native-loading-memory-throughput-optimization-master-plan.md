# Rudy Lang — LFM3 Native Loading, Memory & Throughput Optimization Master Plan

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`
Branch: `master`
Status: IN PROGRESS — F0 phase instrumentation, isolated build, single-run 1/8-token and 1/2/4/8-worker exploratory benchmarks PASS. Repeated p95 and official PyTorch full-sequence F1 remain PENDING. Production NO-GO.
Scope: first-party C11/native Rudy inference of LFM3-1.7B Q4_K_M, not the unrelated public Go agent project named "rudy".
Policy: in-place only; NO NEW WORKTREE, no branch switch, reset, stash, clean, overwrite of other work, or push unless expressly requested. Respect concurrent Python 3.15.2 work and dirty files. No llama.cpp/ggml DLL/ABI at runtime; third-party inference may be used only as offline independent oracle/benchmark comparator.


## Progress snapshot — 2026-11-02

- [x] Created native opt-in `RUDY_LFM3_PROFILE_PHASES=1` markers, isolated MSVC Release test build and strict JSON benchmark launcher.
- [x] Verified real GGUF SHA-256 in the 8-token baseline; 1-token and 8-token chat exit 0, first generated ID/text unchanged.
- [x] Completed exploratory 1/2/4/8-worker sweep (n=1 per setting, Windows 8C/16T). Strong prefill scaling observed; NOT evidence of 4-vCPU production performance.
- [x] Ran native generation, tokenizer, forward and sampling scoped suites + 7 Python benchmark parser unit tests.
- [x] F1-lite new first-party `rudy_lfm3_forward_token_prefill` for early prompt tokens: preserve all 24 layers and per-token rollback but skip unused final RMSNorm; complete byte-exact ShortConv/KV state and final token/logit comparisons passed, late-layer failure rollback tested.
- [x] A/B reproducibility: `RUDY_LFM3_PREFILL_LEGACY=1` restores old path. Six scoped JSON runs saved; perf effect NOT demonstrated because host contention/outliers. Do not claim batched execution or model throughput speedup.
- [x] F3 Linux/POSIX native matvec and 128k greedy scorer: bounded pthread 1/2/4/8-worker paths replace forced serial; GCC WSL standalone failure-atomicity test and REAL GGUF full-layer forward with 1/2/4/8 full-vocab argmax parity PASS.
- [ ] F3 remaining: actual Instabox CPU quota/p95, Linux full-suite CI and pthread failure injection; no throughput claim yet.
- [x] R8-E9 extended native chat: 64-turn typed user/assistant/tool history, trusted tool schemas, tool-call/result XML, deferred tool search, thinking preserve/strip, and bounded XML call parser; five pinned official LiquidAI Jinja2+HF tokenizer ID oracles match exactly.
- [x] R8-E9 generation bound increased 32 -> 1024 tokens/call; a real 40-token GGUF chat test and a real typed-message one-token GGUF chat test pass. Do not claim 1024-token throughput SLA.
- [x] R8-E9 256K cache admission estimate verified: 6,461,032,508 bytes (~6.017 GiB) in current F32 cache format excluding GGUF mmap; 256K request with insufficient budget refuses before allocation.
- [x] R8-E10 multi-tool calls (up to 8 per assistant turn), typed JSON values (number/bool/null/object/array), strict native JSON and trusted-schema syntax validation, and fail-closed XML parser hardening. Two new official LiquidAI Jinja/tokenizer oracles (161 and 190 IDs) match exactly; Ubuntu/WSL real-GGUF tokenizer under ASan+UBSan PASS.
- R8-E10 audit: `docs/audits/2026-11-02-rudy-lfm3-r8e10-multicall-typed-json-hardening-audit.md`; Linux source oracle: `tools/ai/lfm3_posix_chat_extended_smoke.c`.
- [x] R8-E11 consecutive identical nonempty `tool_call_id` results now merge into one official-LiquidAI tool message. Text/JSON/reference multipart results and adjacent reference grouping match three additional pinned Jinja/tokenizer oracles (112 / 194 / 132 IDs). Windows MSVC targeted suite and Ubuntu GCC ASan+UBSan real GGUF tokenizer smoke PASS.
- [ ] KV lifecycle optimization: current F32 cache reset/free touches full capacity, even when almost no tokens are stored. An active-slot scrub remediation was designed but the write was **blocked by connector safety checks**; NOT installed, no RSS or 256K throughput claim.
- R8-E11 audit: `docs/audits/2026-11-02-rudy-lfm3-r8e11-tool-id-merge-multipart-verification.md`.
- [ ] R8-E9/E10 remaining: actual 256K text generation and paged/compressed KV, 8-GiB cgroup budget, caller-bound tool-ID authorization and dynamic additional_tools forms, image/video payloads, automatic canonical JSON rendering for native objects, complete upstream template coverage, tool-execution policy integration, official long-context PyTorch oracle and production sign-off. Typed prompt builder intentionally capped to 8192 tokens.
- R8-E9 audit: `docs/audits/2026-11-02-rudy-lfm3-r8e9-multiturn-toolcalling-longcontext-native-api-audit.md` and pinned fixtures `docs/audits/2026-11-02-rudy-lfm3-extended-upstream-jinja-fixtures.json`.
- [ ] F0 remaining: repeated fixed-host trials, cold/warm partition, detailed page-fault/CPU-per-op profiling, true Instabox container test, full 232-suite regression.
- [ ] F1 remaining: official checkpoint weights (local HF snapshot currently tokenizer/model sources only), independent PyTorch 8/32 token logit/token-ID parity.
- Audit: `docs/audits/2026-11-02-rudy-lfm3-f0-phase-profile-and-parity-readiness-audit.md`. All results in scoped JSON, no algorithmic speedup claimed.
- F1-lite audit: `docs/audits/2026-11-02-rudy-lfm3-f1-lite-prefill-state-parity-and-benchmark.md`. Strong algorithmic safety proof; production and full batched prefill remain PENDING.

## 0. Baseline and source-of-truth inventory

- Verified model artifact: `G:\project\cika\build\lfm3_rudy\LFM3-1.7B-Q4_K_M.gguf`, read-only, 1,099,627,808 bytes, SHA256 `3793E1E6E2266919D6E015287221B41100175A98EDDABA92E111AED3B05C93C4`.
- Real topology: 24 layers: 13 gated ShortConv, 5 SWA and 6 global GQA attention, 24 FFNs; embedding 2048; 16 Q heads / 4 KV heads; ShortConv width 7; SWA window 256; Q4_K, Q6_K, F32 tensors.
- Existing native components: `src/ai/native/model.c` (immutable GGUF tensor registry + mapped file), `lfm3.c`, `lfm3_forward.c`, `lfm3_attention*.c`, `lfm3_shortconv.c`, `lfm3_ffn.c`, `lfm3_generate.c`, `lfm3_chat.c`, `lfm3_sampling.c`, `cpu/lfm3_qk*.c`, `cpu/lfm3_matvec.c`.
- Existing milestone: R8-E5 two-token 24-layer native GGUF/NumPy parity and rollback PASS; NOT official LiquidAI PyTorch full-sequence parity. R8-E4B AVX2 QK PASS; R8-E4C exact FP16 scale conversion PASS. Persisted worker-pool and fused AVX2 unpack/dot experiments were slower and reverted.
- Local Windows evidence: full 8-token chat 18.812s, sampled working set ~1106MiB on 8C/16T; affinity 4 logical CPUs 8-token chat 21.109s, 32-token 50.297s. These are *single runs*, NOT stable speedup, 4-vCPU equivalent, total committed-memory peak, or production figures.
- Three-tier scheduler foundation has bounded transfer/residency accounting and file-backed layer cache, but **live native LFM3 decode-hook physical tensor eviction/prefetch is not certified**.
- Current local git tree has unrelated modified/untracked Python compatibility and audit files. Do not touch, stage or commit them. HEAD observed `4c27c46` at planning time.

Primary local evidence:
- `docs/plans/2026-11-01-rudy-lfm3-r8d-native-forward-operators-plan.md`
- `docs/plans/2026-10-30-rudy-native-inference-runtime-master-plan.md`
- `docs/plans/2026-10-30-rudy-three-tier-memory-scheduler.md`
- `docs/audits/2026-11-02-rudy-r8e5-full24-two-token-independent-verification.md`
- `docs/audits/2026-11-02-rudy-r8e4c-fp16-bitlevel-cpu-affinity-verification.md`
- `docs/audits/2026-10-31-rudy-native-r7-memory-integration-audit.md`

## 1. Goals and explicit non-goals

### Goals
1. Decrease cold-start-to-ready and cold-start-to-first-token with measured CPU/RSS/disk I/O, without loading/copying whole dequantized model.
2. Decrease warm TTFT and per-token decode latency on CPU-only machines, especially real 4-vCPU/8-GiB Instabox.
3. Preserve exact or bounded-tolerance numerical semantics against independent official/oracle traces; never claim speed without quality parity.
4. Make a bounded live native VRAM/RAM/NVMe residency path with measured *physical* transfers, pinning and eviction; fallback cleanly on unsupported hosts.
5. Build opt-in, tested native CUDA offload, not simulated device-migration counters.
6. Establish reproducible p50/p95 and end-to-end comparisons against an independently pinned reference backend.

### Non-goals for this milestone
- No full 256K-context release claim, multi-GPU tensor parallelism, 32B/70B inference certification, audio/vision, custom training, or permanent conversion of model files to FP32.
- No llama.cpp runtime library, DLL, linked inference engine, or proxy calling llama-server in the native production route.
- Do not optimize third-party provider clients instead of the native C11 loader; the previous Deep Research misidentified Rudy as the unrelated Go project `guygrigsby/rudy`.

## 2. Engineering phases and exit gates

### F0 / P0 — Baseline, reproducibility, instrumentation

Tasks:
- [ ] Lock reproducibility manifest: Rudy HEAD, CMake/MSVC/Clang version, CPU topology, GPU driver, OS, model SHA, model/license/runtime revision and build flags.
- [ ] Add separate spans for metadata parse, mmap open, tensor binding, first page fault/weight read, session KV allocation, first prefill, first decode, sampling, detokenization and release.
- [ ] Extend `tools/ai/lfm3_r8e4_perf_probe.py` with machine-readable cold/warm run manifest, CPU affinity, peak RSS, private commit where available, page faults, bytes read, per-token timestamps, p50/p95, perf counter validity flags. Do not report an OS page-cache warm run as truly cold-cache.
- [ ] Partition measurements: cold process+warm file cache, warm process+cold prompt cache, warm process+warm prompt cache. Truly cold OS cache must be measured only by an explicitly documented safe host procedure.
- [ ] Benchmark at least 10 clean repetitions per small configuration and 30 for stable p95 candidates; save raw observations, not just averages.
- [ ] Separate loader performance from serving/decoding performance; compare exact same model, revision, prompt and tokens across tests.
Deliverables: `docs/audits/2026-11-02-rudy-lfm3-f0-baseline.json` and matching audit Markdown.
Gate: test harness exit=0, exact model SHA validated, no missing/unlabeled metric silently treated as zero.

### F1 / P0 — Official multi-token correctness before optimization

Tasks:
- [ ] Generate independent official LiquidAI checkpoint/tokenizer traces for *natural prompts* at 1/8/32 output tokens: prompt token IDs, per-layer activation checks where feasible, top-k/logits, greedy IDs, text and EOS behavior.
- [ ] Distinguish reference precision: BF16 official weights vs quantized GGUF; use tolerances reflecting quantization. Also compare same GGUF to an independent known-correct decoder, pinned build, as a second reference.
- [ ] Test 13 ShortConv state updates, six global and five SWA caches, RoPE (partial global/full SWA), causal continuation, reset, and token boundaries 255/256/257.
- [ ] Prove failure rollback, deterministic cancellation, concurrent session isolation and no stale pointers after unmap/reload.
- [ ] Run tokenizer, QK, attention, FFN, generation, sampling, chat and BitNet regression suites and full native test matrix; add ASan/UBSan or supported Windows equivalent and fuzz malformed GGUF inputs.
Gate: no unresolved mismatch in selected representative traces; explicit tolerance contract; failed official parity means NO-GO regardless of benchmark speed.

### F2 / P0 — Native model load and mmap pipeline

Tasks:
- [ ] Profile `rudy_native_model_bind` (`src/ai/native/model.c`) and `rudy_mapped_file_open` separately; verify that mapped bytes are not dequantized/copied wholesale, ensure descriptors point inside live mapped region only.
- [ ] Design bounded `ModelLoadPolicy`: `mmap_lazy` (default), `mmap_prefetch` (opt-in), `read_buffered` (fallback only); each records actual loaded/prefetched bytes and peak commit.
- [ ] Add asynchronous page-prefetch hints for imminent layer weights, limited by I/O budget and memory-pressure policy; prioritize locality, do not blindly prefetch entire 1.1-GB GGUF on low-RAM hosts.
- [ ] Decouple immutable weight mapping (shareable) from per-session caches; optional persistent in-process model lifetime for warm requests, with refcounted close and safe failure unwinding.
- [ ] Verify overflow/bounds/hash-before-ready; reuse verified local artifact without network download in request path; avoid redundant full-file SHA for every request (verify once per immutable revision load).
- [ ] Test file truncation, remap failure, checksum mismatch, cancellation mid-prefetch, concurrent bind/unbind and disk/cache pressure.
Candidate APIs (illustrative only): `rudy_native_model_load_ex(path, &policy, &binding, &stats)`, `rudy_native_model_prefetch_layers(binding, first, count, max_bytes)`. Do not change stable APIs until tests specify backward compatibility.
Gate: wall-clock loading improvement established with p50/p95 or reduced cold TTFT; no increase in peak *committed* memory beyond approved budget; exact parity unchanged.

### F3 / P0 — CPU kernel efficiency, not speculative complexity

Tasks:
- [ ] Profile contribution of Q4_K/Q6_K decode, row-dot, matvec, RMSNorm, RoPE, ShortConv, attention, FFN and 128k tied-head logits; prioritize measured dominant wall-time.
- [ ] Audit `src/ai/native/cpu/lfm3_matvec.c`: on Windows it currently creates/joins worker threads per matvec call; non-Windows forces serial. Quantify creation overhead, allocations and per-op row partition cost.
- [ ] Try thread-local/bounded scratch reuse and allocation amortization first; evaluate persistent pool *only behind experimental flag* and retain only if controlled A/B beats prior reverted pooled trial.
- [ ] Evaluate AVX2 QK block-decode/dot pipeline with better register reuse, software pipelining and FMA/AVX2 where actually safe; compare FP64 accumulation semantics and independent packed-oracle bounds.
- [ ] Add portable Linux pthread-based bounded parallel matvec only if actual Linux tests show improvement and cancellation/cleanup are safe.
- [ ] Benchmark work distribution (1/2/4/8 workers), tiny vs large matrices, 4 vCPU quota, CPU feature fallback, cache misses; avoid oversubscription and expensive worker startup at low row counts.
- [ ] Consider speeding up 128k-vocabulary scoring with safe row partition and optional hierarchical candidate selection *only* if it preserves exact greedy argmax; no approximate top-k hidden in production.
Gate: candidate end-to-end p50 decode latency improvement >=15% on at least one target host **without >10% p95 regression on target workloads**, and same greedy output/oracle tolerances. Discard negative experiments explicitly.

### F4 / P1 — Sequence state, KV and prefill

Tasks:
- [ ] Review `rudy_lfm3_forward_session_init` in `lfm3_forward.c`: global KV capacity preallocated across six global attention layers and SWA fixed ring capacity 256 across five layers. Report exact bytes at each context length.
- [ ] Evaluate page/chunk growth for global KV instead of allocating full possible capacity up front; preserve bounded total cache budget with admission control and rollback.
- [ ] Check sequence-level ShortConv state ownership, attention cache ring window offsets and state snapshot atomicity on error/cancellation.
- [ ] Implement prompt-prefix reuse only after persistent session lifecycle and model/tokenizer/adapter/cache-key isolation; never share unverified mutable cache across tenants.
- [ ] Add bounded chunked prefill to amortize launch overhead while testing exact stepwise-vs-chunked logits at 128, 2K, 8K and 32K contexts. Contexts above certified memory budget must fail clearly.
Gate: cache numerical agreement, memory budget honored and no inter-session leakage; measure true prefill tokens/s, TTFT and per-token memory.

### F5 / P1 — *Physical* native VRAM → RAM → NVMe integration

Tasks:
- [ ] Integrate validated native GGUF tensor views into the existing residency registry and three-tier transfer queue; make decoder layer entry/exit trigger pin/unpin and next-layer prefetch (not just bookkeeping).
- [ ] Keep exact GPU and CPU buffer ownership, lifetime, version/generation and checksums; reserve destination before release, commit residency only after copy+verification.
- [ ] Implement bounded LRU/lookahead eviction only for unpinned, non-inflight, inactive tensors; preserve model's immutable GGUF backing on disk.
- [ ] Avoid disk thrashing by measuring PCIe copy and NVMe bandwidth versus compute latency; add configurable hot/cold layer selection with minimum residence hysteresis.
- [ ] Test RAM budgets 0.5/1/2/4 GiB where feasible, failure injection (OOM, short read, corrupt block, cancellation), and exact greedy output parity for 8/32-token prompts.
- [ ] Demonstrate real page eviction/movement with host telemetry, *not* simply a lower logical budget or process RSS.
Gate: real decoding succeeds under a physical memory cap with bounded transfers and unchanged outputs; any lack of physical residency proof means feature remains experimental.

### F6 / P1 — Native GPU/CUDA LFM3 execution

Tasks:
- [ ] Audit existing Rudy CUDA tensor/transfer primitives against specific LFM3 operations; create separate kernel capability matrix rather than enabling fictitious GPU support.
- [ ] Implement small, independently tested projection/quantized matvec and RMSNorm operators first; then ShortConv, RoPE+GQA+SWA/global attention, residual and sampling as supported.
- [ ] Add explicit CPU/GPU placement map, per-layer GPU bytes and transfer counts; fail safely back to CPU if a required operation is unsupported *before* a partially committed decode step.
- [ ] Test on RTX 3070 Ti 8-GB machine first; then a provisioned Instabox GPU if available. Compare FP32/quantized outputs to independent CPU reference within agreed tolerances.
- [ ] Prevent GPU temporary workspace + KV caches from silently exhausting VRAM; integrate F5 budget admission and residency.
Gate: real complete 8/32-token LFM3 GPU end-to-end generation with evidence of CUDA kernel execution, valid parity, measured VRAM and no llama/ggml runtime dependency.

### F7 / P1 — Warmup, request scheduling and throughput

Tasks:
- [ ] Define safe model lifecycle states: UNLOADED → VALIDATING → MMAPPED → TENSORS_BOUND → WARMING → READY → DRAINING/FAILED.
- [ ] Warmup uses same native inference route as production; readiness requires real 1-token/short-prompt pass and exact artifact identity.
- [ ] Add bounded per-session memory reservation and fair request queue; compare 1/2/4/8 parallel sessions under 4 vCPU rather than multiplying OS worker threads indiscriminately.
- [ ] If batching is attempted, preserve ShortConv state, SWA/global cache and masks per sequence; certify batch-size invariance and cancellation rollback.
- [ ] Use deterministic prompt templating and tokenizer hash; privacy-safe cache partition keys should include model revision, tokenizer revision, adapter identity and tenant/session scope.
Gate: p95 latency and throughput measured at concurrency 1/2/4/8 with no starvation, no cross-session corruption and no unbounded queue/memory growth.

### F8 / P0 — Independent certification and release

Tasks:
- [ ] On real Instabox CPU 4 vCPU/8 GiB: run cold/warm loading, 8- and 32-token generation, prompts 128/2K/8K, concurrency 1/2/4/8, 30 samples for p95 where possible, RSS/private memory/cgroup peak, page faults, disk I/O, timeouts and OOM behavior.
- [ ] Repeat best candidates on Windows host and Linux CI, with forced scalar (no AVX2), AVX2-capable, no-GPU and GPU environments.
- [ ] Run complete Rudy test suite plus independent test review; verify BitNet and Python runtime changes are not overwritten.
- [ ] Verify native binary dependency graph: no llama.dll/ggml.dll, no system shell inference proxy, no runtime external Python/gguf dependency.
- [ ] Record raw data, exact commit SHA, compilation flags, source manifests, pass/fail/exit codes and independent GO/NO-GO release verdict.
- [ ] Update README / FEATURES only after corresponding real tests prove support. No automatic production release.

## 3. Experiment scoreboard (must be filled with real data)

| ID | Candidate | Baseline | Primary metric | Pass criteria |
|---|---|---|---|---|
| E01 | native mmap lazy vs hinted prefetch | current model_bind | cold p95 first-token, page faults | improvement with bounded committed RAM |
| E02 | read-only mapped model reuse | startup/load per process | warm request TTFT | no stale mapping or resource leak |
| E03 | scratch reuse for QK matvec | R8-E4C | decode p50/p95 | >=15% faster where adopted, parity |
| E04 | controlled SIMD candidate | AVX2 R8-E4C | Q4_K/Q6_K row-dot and 8/32 chat | positive E2E A/B; otherwise reject |
| E05 | Linux portable worker partition | current Linux serial | 4-vCPU tok/s and CPU time | no oversubscription, bounded worker exit |
| E06 | lazy/global KV allocation | current preallocated session | private memory at 2K/8K | cap respected, no parity change |
| E07 | pinned native layer prefetch | current static mmap | live NVMe bytes + stalled decode | actual residency movement + no regressions |
| E08 | native CUDA kernels | CPU-only native | tok/s, VRAM and correctness | full end-to-end output parity |
| E09 | prefill chunk sweep | token-by-token reference | prefill tok/s, TTFT, peak RAM | exact tokens, lower p95 |
| E10 | queue/fair-session scheduling | single session | p95 queue + throughput c=4 | no starvation, memory bounds |

Engineering targets, not measured facts: >=15% end-to-end speedup for adopted CPU optimizations; cold-start >=25% faster where load path is proven bottleneck; p95 degradation <=10% on mandatory workloads; no hidden quality loss; remain <=8-GiB memory limit on real Instabox (with measured headroom). Never label a target as achieved without raw evidence.

## 4. Dependency order and iteration protocol

F0 → F1 → (F2 + F3 independent, carefully isolated) → F4 → F5 → F6 → F7 → F8.
F6 can be prototyped separately after F1 but cannot be released before memory and parity gates. Each phase:
1. Read and audit existing implementation before editing.
2. Write one hypothesis with A/B conditions and rollback procedure.
3. Make small, scoped change; preserve concurrent edits.
4. Build, run focused correctness/negative tests, then benchmark.
5. Compare repeated samples; reject slower or unsafe variants.
6. Save audit with exact evidence and independent review.
7. Commit only scoped files when appropriate; do not push absent permission.
8. Maintain NO-GO until end-to-end production gate passes.

## 5. Immediate next actions

- [ ] Start F0: extend benchmark probe to disaggregate mmap/bind/warm/prefill/decode and repeated p50/p95; take stable 4-worker Win host baseline, then real Instabox once provisioned.
- [ ] In parallel, prepare F1 official LiquidAI BF16/GGUF reference traces for real 8/32-token chat; no kernel change until correctness basis agreed.
- [ ] Examine `lfm3_matvec.c` per-call thread creation and temporary allocation; profile before proposing reusable buffer/pool.
- [ ] Analyze page-fault and first-touch behavior of `model.c`; design bounded prefetch policy instead of preloading all weights.
- [ ] Create independent reviewer checklist for GPU and tier scheduler gates.
- [ ] Keep unrelated active Python 3.15.2 changes untouched.

## 6. External reference material (design only)

- LFM3 official: https://huggingface.co/LiquidAI/LFM3-1.7B
- Official quantized artifact: https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF
- Official ONNX format for comparison: https://huggingface.co/LiquidAI/LFM3-1.7B-ONNX
- Liquid AI architecture: https://www.liquid.ai/blog/lfm3
- llama.cpp server design/reference benchmark only: https://github.com/ggml-org/llama.cpp/tree/master/tools/server
- Reminder: third-party backends are reference candidates, NOT runtime dependencies of Rudy's first-party native inference path.
