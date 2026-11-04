# Rudy Lang — LFM3 Native Loading, Memory & Throughput Optimization Master Plan

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `G:\project\rudy-lang`
Branch: `master`
Status: IN PROGRESS — F0 phase instrumentation, isolated build, single-run 1/8-token and 1/2/4/8-worker exploratory benchmarks PASS. Repeated p95 and official PyTorch full-sequence F1 remain PENDING. Production NO-GO.
Scope: first-party C11/native Rudy inference of LFM3-1.7B Q4_K_M, not the unrelated public Go agent project named "rudy".
Policy: in-place only; NO NEW WORKTREE, no branch switch, reset, stash, clean, overwrite of other work, or push unless expressly requested. Respect concurrent Python 3.15.2 work and dirty files. No llama.cpp/ggml DLL/ABI at runtime; third-party inference may be used only as offline independent oracle/benchmark comparator.


## Progress snapshot — 2026-11-02

- [x] **R8-E30 HEAD BitNet recertification**: branch master commit `5209b1d` (with existing other-agent working-tree changes) rebuilt into `build/r8e30_head/Release/rudy_test.exe`; exact SHA256 `60f8ba25110898f7e3044415a8ef78a4bfc7a26594bc5e7b7caee2de41718a94`. **232/232 native regression suite PASS**: 222/222 + BitNet heavy suite223 1/1 (675.062 CPU seconds; cancellation/KV rollback/overflow) + LFM3 tail9 9/9. Verified full suite names/exit codes and same binary checksum, 0 missing. Evidence `docs/audits/2026-11-02-rudy-r8e30-head-232-certified.json`. **Dirty shared source checkout** means clean pinned-source replay remains OPEN.
- [x] **R8-E30 synthetic ID/EN quality exploration**: independent official LiquidAI BF16 12 first-token prompts (6 ID / 6 EN) with original HF/Jinja tokenizer. Linux/WSL real Rudy Q6 original GGUF queue had **8 completed** (6 equal BF16 first IDs, 2 different) and **4 unverified** after bounded 280s timeout, repeat of same first prompt 190s timeout. Exact native prompt IDs matched official upstream. No false PASS. Report `docs/audits/2026-11-02-rudy-r8e30-customer-12case-local-partial-quality-audit.json`.
- [x] **R8-E30 Q8 quality counterexample**: original Q8_0 native Rudy fixed ID refund first-token difference (79635) but NOT EN shipping (remains 92022 vs BF16 20315). Full model hashes and prompt IDs verified, first-party actual queue `EXIT_OK`, Q8 scoped RSS 1811 MiB. Certificate `docs/audits/2026-11-02-rudy-r8e30-q6-vs-q8-two-divergences.json`; no hardcoded logits or global precision override.
- [x] **R8-E30 CPU A/B**: same Windows Rudy binary and Q6 `en_stock` prompt, 4 workers both modes. Legacy prefill 29.63s vs experimental winpool+stack prefill 29.91s, same greedy ID49. **No experimental speedup proved**; do not enable globally. `docs/audits/2026-11-02-rudy-r8e30-winpool4-prefill-ab.json`.
- [x] **R8-E30 negative controls**: 10/10 synthetic corpus partial-run validator plus 7/7 Q6→Q8 precision validator, **17/17 PASS**.
- [ ] **R8-E30 production blocker**: Instabox dashboard 4 vCPU/8 GiB visible but xterm readback unavailable and metrics display no data; registered SSH `instabox-vision` also failed root verification/health check. No live shell commands or cgroup/resource benchmark could be run safely. Larger *natural* ID/EN gold, multi-turn/long-context model quality and actual latency p95 remain pending. Audit `docs/audits/2026-11-02-rudy-r8e30-head-recertification-customer-quality-instabox-gates.md`. **Production NO-GO**, no worktrees, no commit/push.

- [!] **Concurrent HEAD revision caveat:** after R8-E29 verification the shared `master` HEAD advanced from `898c662` to `5209b1d` (`feat(native-bitnet): bound parallel inference and Linux cgroup admission E24-E29`). **R8-E29 232/232 and 6-case 43/43 PASS belong to frozen native executable SHA `94d7479a...` built before this additional commit**, not yet to the newly changed source HEAD. Next clean-build regression should verify this new BitNet admission change separately. No unrelated code reverted/staged.

- [x] **R8-E29 six-case first-party native Rudy Q6_K BF16 quality certification PASS**: original official LiquidAI 286-tensor BF16 pretrained checkpoint compared independently to official Q6_K GGUF using same Rudy Windows MSVC Release 24-layer executable SHA `94d7479a8424a822a8f7a9e9131a8c277c2c5c934053e7a26335416eb5f2221e`. All six official Jinja/tokenizer prompt IDs match; all greedy sequences **43/43 token IDs**: `hi` 10/10 including EOS, Indonesian math 8/8, UTF-8 system 1/1, thinking system+Halo 8/8, thinking multiline 8/8, empty system 8/8.
- [x] E29 adds research fixture cases `multiline` and `empty_system` and independent offline BF16 branch, plus a strict audited six-case same-SHA evidence combiner. Source Jinja/tokenizer oracle JSON **full file SHA** pinned; original Q6_K SHA and entire official pretrained BF16 safetensors SHA checked; all 6 native per-suite logs and BF16 outputs revalidated. Certificate: `docs/audits/2026-11-02-rudy-r8e29-six-case-q6-vs-bf16-certified.json` `SCOPED_SIX_CASE_BF16_PARITY_PASS` (production NO-GO).
- [x] E29 testing: **12/12** independent new quality negative controls PASS, **9/9** native Rudy LFM3 tail suites PASS on the new exact binary (tokenizer, conv, real full forward, sampling, generation, chat, official trace and version sync). No production runtime code, streaming algorithm or default precision changed.
- [x] **R8-E29 latest exact binary now 232/232 native suite PASS**, independently verified from a single SHA256 `94d7479a8424a822a8f7a9e9131a8c277c2c5c934053e7a26335416eb5f2221e`: suites 1–222 = 222 PASS, suite 223 real BitNet R5/rollback/overflow = 1 PASS (777.49 CPU seconds), suites 224–232 = 9 PASS. Aggregate: `docs/audits/2026-11-02-rudy-r8e29-full-232-native-regression.json`. Same binary SHA used for all six quality cases. New negative certificate tests **10/10 PASS**, total new E29 tests **22/22 PASS**.
- [ ] **R8-E29 next production gates**: clean pinned-source CI replay, much larger natural ID/EN quality corpus incl. 32+/256-token teacher-forcing, actual Instabox 4 vCPU/8 GiB resource p50/p95 with HTTP health and bounded multi-session fairness. Scoped six-case 43-token and 232-suite local gates are PASS, but **overall production remains NO-GO**. No worktree or commit/push.
- Audit: `docs/audits/2026-11-02-rudy-r8e29-six-case-q6-quality-certification-audit.md`.

- [x] **R8-E28 fixed BF16 quality-evidence trust boundary:** quality launcher now requires full SHA256 of **actual 3.46-GB original LiquidAI BF16 checkpoint**, exactly pinned per-case BF16 JSON file bytes, identical case/EOS policy and **full** reference greedy token coverage (short prefix permitted only with explicit diagnostic override). Existing Q4 compact still fails on known math prompt; no logits/weights altered.
- [x] **R8-E28 Q6 quality certificate: 3/3 real native Rudy cases, 19/19 BF16 greedy IDs**: math Indonesian **8/8**, English Hi **10/10 through EOS 124900**, Indonesian UTF8 system/emoji **1/1**. All native traces from identical newer MSVC Release Rudy executable SHA starting `003b9b88ae1b68ff`; original GGUF Q6 checksum verified. Narrow quality finding only; **NOT broad language/long-context production certification**.
- [x] New independent certificate `tools/ai/lfm3_r8e28_quality_certify.py`, result `docs/audits/2026-11-02-rudy-r8e28-q6-3case-pinned-quality-cert.json` SCOPED_QUALITY_PASS, production_approval NO_GO. Hardened preset unit tests **16/16**, independent certificate negative tests **11/11**, native queue tests **6/6**, all PASS.
- [x] **R8-E28 latest E27 Windows MSVC native executable: 232/232 PASS** from a single executable SHA256 `003b9b88ae1b68ff0228e75da96c6e460857bf7a1f02970b1af7edfee1a09a2b`: suites 1–222 **222/222**, suite 223 real BitNet 30-layer and R5 **1/1** (801.50 seconds; rollback/abort/overflow preserved), suites 224–232 **9/9**. Every PASS independently verified through exact suite name, exit code 0 and complete successful log. Aggregate `docs/audits/2026-11-02-rudy-r8e28-current-binary-full-232-verified.json`, same executable SHA as three Q6/BF16 quality tests; **not** a clean-source CI or Instabox production GO.
- [ ] Instabox dashboard reachable and machine `smart-seller-vision-01` observed Running at 4 vCPU / 8 GiB after opening detail from a Paused state, but web terminal remained unreadable. Verified command dispatch refused without terminal text; **no live model benchmark on instance** and overall production still NO-GO. No remotely issued shell benchmark.
- Audit: `docs/audits/2026-11-02-rudy-r8e28-strict-3case-quality-and-current-binary-regression.md`.

- [x] **R8-E27 Q6 quality-first remediation (scoped)**: proved original Q4_K_M math Indonesian prompt divergence is model quantization/weight precision, not a demonstrated native matvec bug; selected verified **official Q6_K** in explicit `quality` preset while preserving Q4 `compact` and Q8_0 `maximum`, without artificial logit corrections. Original official 21-token Jinja prompt `Berapa hasil 12 dikali 7?` (8 generated tokens): current fresh MSVC Rudy Q6_K **8/8** BF16 greedy ID match, Q8_0 **8/8**, Q4 **0/1** explicitly fails quality gate despite valid native exit. All true model SHA256s checked.
- [x] New `tools/ai/lfm3_quality_preset.py` fail-closed original model SHA and first-party native executable verification with real trace and independent BF16 prefix comparison; new `tools/ai/lfm3_quality_queue.py` makes Q6 `quality` selectable for the **actual native Rudy queue** using `os.execve`, without replacing Rudy's inference runtime. Quality preset tests **11/11 PASS**, queue wrapper tests **6/6 PASS**.
- [x] Linux/WSL **real native Rudy Q6 queue** processed the problematic Indonesian math prompt: `first_id=24359`, `EXIT_OK served=1 model_loads=1`, reported peak RSS **1411.75 MiB** (WSL, NOT Instabox); Windows newer build `testNativeLFM3ChatSuite` and `testNativeLFM3GenerateSuite` targeted regressions PASS.
- [ ] R8-E27 open: quality across diverse ID/EN long cases, source-pinned full 232-suite recheck on this **newer** binary, official BF16 32+/teacher-forced logits, genuine 4-vCPU/8-GiB Instabox throughput/cgroup and concurrent queue fairness. **Production remains NO-GO**. Prior 232/232 applies to R8-E23 pinned binary only.
- Audit: `docs/audits/2026-11-02-rudy-r8e27-q6-quality-first-remediation.md`.


- [x] **R8-E25 independent official BF16 quality evidence:** actually reloaded official LiquidAI/LFM3-1.7B 286-tensor BF16 checkpoint offline (3,457,635,448 bytes, SHA-256 reverified `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`) against **recorded first-party Rudy Q4_K_M native traces** with exact matching prompt token IDs. PyTorch used as independent evaluator **only**, not Rudy runtime.
- [x] E25 cases: English `Hi` **10/10 greedy token IDs identical up to and including EOS**; UTF-8/system `Apa kabar? 😊` **1/1**; Indonesian math `Berapa hasil 12 dikali 7?` **0/8 prefix** (BF16 first token **24359**, native Q4 **873**). This Q4 first-token quality divergence is explicit and not silently classified PASS. Source native traces were collected in R8-E8/E9, **not generated from current HEAD this round**.
- [x] E25 strict BF16/reference-vs-Rudy quality matrix, verified checkpoint SHA, matched tokenizer prompts, finite logits, exact EOS cutoff and identity of original Rudy trace. **9/9 tests PASS** including false-claim and tampered-input negative cases. Evidence: `docs/audits/2026-11-02-rudy-r8e25-official-bf16-vs-native-quality-matrix.json`.
- [ ] **E25 quality gate NO-GO**: independently verify current Rudy Q4/Q6/Q8 traces across natural ID/EN cases, forced-prefix per-layer/logit BF16 32/256-step comparisons (avoid comparing logits after divergent generated contexts), larger prompt coverage and numerical tolerance decisions. Instabox E24 live 4-vCPU/8-GiB target absent from connected Chrome tabs, so latest live rerun also remains OPEN.
- Audit: `docs/audits/2026-11-02-rudy-r8e25-official-bf16-native-quality-certification-audit.md`.


- [x] **R8-E24 Linux measurement harness:** first-party native Rudy process measurement with executable/model SHA verification, cgroup **v1/v2** CPU quota, throttling and RAM/OOM events, strict actual 4-vCPU/8-GiB qualification, loopback service health checks, process RSS, bounded concurrency, nice priority, per-Rudy-RESULT greedy first-token ID checks, and fail-closed low-memory admission. Native source/runtime remains Rudy; no Ollama/llama.cpp runtime.
- [x] **R8-E24 testable pilot:** Linux/WSL **11/11** probe unit tests PASS (including cgroup v1/v2, missing quota, token quality, false health URL), POSIX native Rudy queue contract PASS, two-process/two-wave synthetic native dry-run **4/4 PASS** (no model inference). A target-only wrapper at `tools/ai/instabox-probes/r8e24_q6_native_live_gate.sh` passed shell syntax checks but was **NOT RUN on Instabox** in this turn.
- [x] **R8-E24 local real model evidence:** Windows 4-logical-CPU affinity, Rudy LFM3-1.7B Q4_K_M GGUF model SHA verified, 2 matvec workers, n=3 each: median wall **21.111 s (12 in + 1 out)** and **33.881 s (12 in + 8 out)**; median 8-output phase prefill **17.542 s**, sampling **2.515 s**, decode **12.393 s**, peak sampled native-process RSS **1106.156 MiB**; exploratory incremental generation ~**0.537 tokens/s** (sampling+decode only). `p95_release_eligible=false`. **Not Instabox**, no API SLO/TTFT claim.
- [x] **Existing historical Instabox Q6 evidence reviewed**, not rerun: older real host 4 vCPU/8 GiB, source different revision, optimized 4-worker AVX2 10-sample first-token p50 **10.1025 s**, interpolated p95 **10.47305 s**, ~1411.77 MiB process RSS; two concurrent native runs each ~19.3 s, plus persistent four-request single-model queue pilot PASS. Do not conflate across source, model or worker settings.
- [ ] **R8-E24 target certification OPEN**: reconnect an authenticated existing Instabox terminal (not present among current CDP tabs), run current-version first-party native Q6 probe with strict cgroup readback, model SHA, service health, 30+ target samples, full cgroup peak RSS and throttle/OOM events, and 1/2/4 concurrency load. Overall production NO-GO despite R8-E23 232/232 regression PASS.
- Audit: `docs/audits/2026-11-02-rudy-r8e24-native-resource-probe-and-live-instabox-gates.md`.


- [x] **R8-E23 local native regression: 232/232 PASS** against one dedicated first-party Rudy Windows MSVC Release executable (SHA-256 `5a963a746274e75bf5ba080d0d580611b30a7ea7ad5aa81a09f0efc11c5aa3e8`). All 232 exact suite names independently verified against subprocess exit code zero + full PASS log and no timeout, split into 1–222 (**222 PASS**), 223 (**1 PASS**) and 224–232 (**9 PASS**). Not a clean-source single-process CI run.
- [x] **R8-E23 suite 223 timeout resolved locally**: `testNativeInferenceSuite` is native BitNet real GGUF full forward/prefill/R5 generation. Completed after **752.922 s elapsed** with all real R4/R5, callback abort and rollback tests intact. Earlier 180/340 s timeouts were too short for the CPU workload; no assertions or tests removed.
- [x] Strict first-party per-suite runner with executable SHA, durable evidence, per-suite timeout overrides, RUNNING state, CPU stage trace and safe resume; evidence combiner rejects partial, duplicate, stale hash, tampered logs and nonzero exit codes. **12/12 runner/combiner unit tests PASS**.
- [x] Separate `build/r8e23_diagnostics` compiled native Windows Rudy build to avoid interrupting another agent's open executable. **No worktree created, no unrelated process killed.**
- [ ] **Next production gate**: clean source-snapshot CI replay, official BF16/PyTorch multilingual/natural-prompt parity, full-model p50/p95 and peak RSS on actual Instabox 4-vCPU/8-GiB container, cgroup/worker fairness and long-context verification. R8-E23 local 232-suite gate PASS does **not** imply production GO.
- Audit: `docs/audits/2026-11-02-rudy-r8e23-local-232-suite-pass-audit.md`.
- Evidence: `docs/audits/2026-11-02-rudy-r8e23-full-232-certified.json`.


- [x] **R8-E18** opt-in online/streaming softmax native LFM3: bounded `double[128]` accumulation per query head, stabilized running max/denominator, single K/V traversal per past token, transactional commit. Available for both FP32 and paged FP16; **legacy two-pass still default**. Session-wide setter rejects mid-sequence changes.
- [x] R8-E18 Linux GCC `-Werror` ASan/UBSan four-way comparison (legacy/streaming × F32/FP16) at global 48, 300, **1024**, and SWA 270 causal steps; rollback/reset and 256-page transition PASS. Experimental corpus had zero output difference between algorithms on the same KV storage, but this does not guarantee bit identity for general prompts.
- [x] R8-E18 single-layer real-geometry 384-token O2 CPU A/B: baseline/streaming 1141.685/913.358, 1019.035/890.426, 1050.981/958.669 ms, or **1.10–1.25×** on three isolated runs; identical output checksums. **Not a full-model/Instabox acceleration claim.**
- [x] R8-E18 real 24-layer LFM3 GGUF **32-token** streaming paged-FP16 vs FP32 legacy suite output PASS, sampled 11/11 greedy argmax checkpoints and max output abs delta **0.142930448**; long-test wrapper exit undefined, but detailed suite log shows PASS. After an MSVC infinity-constant warning fix, Windows 8-token streaming suite/generation/chat passed with explicit exit 0.
- [ ] R8-E18 open: independent official BF16/PyTorch 32+/256+ token and diverse natural-prompt quality, full-model p50/p95/RSS on real Instabox 4 vCPU/8 GiB, fault injection/allocator denials across pages, full 232 suites. **Streaming remains opt-in**.
- Audit: `docs/audits/2026-11-02-rudy-lfm3-r8e18-streaming-softmax-long-context-audit.md`.


- [x] **R8-E17** bounded attention softmax scratch: local double[257] for all 256-token SWA and short GLOBAL histories; larger global contexts use checked heap fallback. Equivalent math and transactional updates. Compile-only forced-heap control permits independent old-vs-new comparison.
- [x] R8-E17 allocation instrument: 25,000 short-global and SWA inference steps previously performed **25,000 malloc + 25,000 free** each; optimized path makes **zero** of either, with numerically identical outputs. CPU-time microbenchmark was noisy with no repeatable meaningful speedup claim; target-host throughput still unproven.
- [x] R8-E17 opt-in real **32-token** Windows MSVC GGUF 24-layer FP32-vs-paged-FP16 run: **PASS**, max normalized-vector abs delta **0.142930448**, selected 11/11 full-vocab argmax checkpoints identical (baseline eight + t15/t23/t31). First 3 F32 tokens independently checked with NumPy; no independent 32-token PyTorch oracle.
- [x] R8-E17 GCC ASan/UBSan stack and forced-heap path: global 48/260 token, SWA 258 token including 257-score heap threshold and ring wrap; reset/rollback PASS. Native GGUF generation/chat PASS. **FP32 stays default**.
- [ ] R8-E17 follow-up: **R8-E18 implemented experimental online softmax** with isolated numerical/speed checks; remaining independent BF16/PyTorch long-prompt parity, full-model RSS/p50/p95 Instabox benchmarks, real natural-prompt evaluations and full 232-suite CI.
- Audit: `docs/audits/2026-11-02-rudy-lfm3-r8e17-bounded-softmax-scratch-32token-gguf-audit.md`.


- [x] **R8-E16** native paged-FP16 attention now decodes only the requested K/V head; V values accumulate time-major with **one V-head decode per past token and query head**, removing up to 128 redundant whole-KV-row decodes per output dimension. FP32 branch preserved without changed arithmetic.
- [x] R8-E16 isolated C11 GCC `-O2` FP16 decoder A/B benchmark: old 536.996/535.578/845.004 CPU-ms vs optimized 1.473/1.490/3.194 CPU-ms on a 128-token 16-query-head test, all results **numerically exact**. This is a **kernel-only** speedup 264–365×; **NOT** end-to-end model speedup.
- [x] R8-E16 Linux ASan+UBSan attention tests: GLOBAL 48 and **260 tokens crossing the 256-token lazy-page boundary**, SWA 258 tokens with ring rollover, rollback/reset, and transactional invalid head-read. Windows MSVC full real GGUF 8-token F32/FP16 top-1 ID parity still 8/8; F32 generation PASS.
- [ ] R8-E16 production gate: full-model 4-vCPU Instabox p50/p95+RSS, diverse real GGUF long-prompt quality and independent BF16/PyTorch logits (R8-E17 already passed one deterministic 32-token FP16-vs-F32 run), cross-page OOM/failure fuzz, full 232-suite regression. **FP16 stays opt-in.**
- Audit: `docs/audits/2026-11-02-rudy-lfm3-r8e16-fp16-decode-head-only-optimization.md`.


- [x] **R8-E15B** paged FP16 KV now runs inside opt-in real 24-layer LFM3-1.7B GGUF forward: attention paged FP16 on-demand decode, shared F32/FP16 one-token checkpoints, both attention-block and whole-token rollback, allocation-page refunds, fixed per-layer session-budget admission and actual usage reporting. FP32 is still default.
- [x] Real GGUF **8-token** sequential verification: F32/FP16 full-vocabulary top-1 IDs identical **0,33305,0,0,4,4,64019,7**, max abs final normalized vector delta **0.019912** across eight tokens. First 3 token-0 logit deltas 0 / 0.003890 / 0.001766. FFN corruption at first and subsequent tokens preserves all 11 cache states/output/budget; reset/replay verified.
- [x] Logical 256K FP16 session **actually generated one real 24-layer token** under 16MiB session cache budget, with page-on-demand allocation. Tiny admitted budget rejects a first-page allocation without publishing output or advancing token. **This does not certify a 256K-token sequence.**
- [x] Linux GCC `-Werror` plus ASan+UBSan integrated paged-FP16 attention: 48 global/258 SWA causal tokens, ring rollover, checkpoint/rollback and reset PASS (max synthetic output delta 2.19e-7 / 1.34e-4). Existing full F32 NumPy/three-token generate/chat suites remain PASS.
- [ ] R8-E15B production gate still open: longer independent BF16/PyTorch 32+/256+ real-model parity, **measured end-to-end** paged-decode CPU throughput after R8-E16's isolated improvement, cancellation/failure-injection, actual 8-GiB Instabox RSS/p50/p95 and full 232-suite regression. **FP16 remains experimental opt-in.**
- Audit: `docs/audits/2026-11-02-rudy-lfm3-r8e15b-full-model-paged-fp16-rollback-verification.md`.


- [x] R8-E15A new standalone experimental IEEE FP16 KV storage + **lazy paged 256-token KV**, admitted memory budgets, position-checked global/SWA append/read, transactional OOM rejection, reset/free scrub. Compiled in first-party CMake target, but **not integrated into attention/forward full model**; F32 remains production default.
- [x] R8-E15A conversion quality: 63,488 finite binary16 roundtrips and 32,768 independent NumPy F32→FP16 vectors bit-for-bit PASS. ASan+UBSan transactional tests for dense/paged global and 260-step SWA PASS. F32 attention with simulated FP16-rounded past KV: 48 global / 260 SWA steps output max delta <5e-7 on synthetic vectors.
- [x] R8-E15A Windows MSVC Release and scoped real 24-layer F32 GGUF forward/generation regression PASS. No full-model FP16 performance/quality claim. Expected 256K FP16 payload 3,236,440,064 bytes before conv/metadata vs existing F32 session 6,461,032,508 bytes.
- [x] R8-E15B **first full-model integration complete** (opt-in FP16, fixed-share budget, block/token rollback), real 3-token GGUF/greedy-ID parity PASS. **Longer official 8/32-token BF16 parity, Instabox memory/CPU certification and production default activation remain pending.**
- R8-E15A audit: `docs/audits/2026-11-02-rudy-lfm3-r8e15a-fp16-paged-kv-experimental-audit.md`.


- [x] R8-E14 optimized FP32 attention reset/free by scrubbing **only successfully published live KV slots**, preserving SWA modulo-wrap, fail-closed ring validation and conservative full scrub on corrupt state at free. Prevents faulting untouched large KV pages solely during reset.
- [x] R8-E14 standalone Ubuntu/WSL GCC `-Werror` ASan/UBSan attention numerical suite and global/SWA reset/replay/rollback PASS. Independent RSS smoke tested 32K configured global capacity (134,479,872 bytes) with 3 tokens + reset/reuse/free, peak RSS delta **0 KiB** on this WSL host (one sample; not Instabox).
- [x] R8-E14 Windows MSVC build and real 24-layer GGUF forward/3-token generation test logs report PASS. Composite command wrapper exit status was unavailable; targeted suite output is retained as evidence.
- [ ] R8-E14 follow-up: experimental paged FP16 backend now integrated in R8-E15B, but **256K full-sequence quality/performance, 8-GiB container certification and full FP16 sign-off remain pending**. Default F32 256K estimate unchanged (~6.017 GiB).
- R8-E14 audit: `docs/audits/2026-11-02-rudy-lfm3-r8e14-live-kv-sparse-rss-verification.md`.


- [x] R8-E13 cgroup v1 CFS quota parser, cgroup v1 mount probes, and Linux `/proc/self/status` CPU-affinity admission added to existing v2 policy. GCC ASan+UBSan and `-Werror` scoped checks PASS; `taskset` restricted to 1/2/4 CPUs confirmed default worker cap exactly 1/2/4.
- [ ] R8-E13 remaining: independently certify cgroup v1/v2 quota readback on a real Instabox container. One WSL GGUF stress test under two-CPU affinity was stopped due to severe contention; no end-to-end throughput claim. Documented in `docs/audits/2026-11-02-rudy-lfm3-r8e13-v1-affinity-cpu-policy-verification.md`.

- [x] R8-E12 Linux cgroup v2 quota/cpuset-aware default matvec + greedy worker policy with thread-safe one-time snapshot; new strict parser with 18 quota + 19 cpuset + 9 combined test vectors; eight concurrent callers verified.
- [x] R8-E12 Ubuntu GCC ASan/UBSan policy smoke, 1/2/4/8 matvec/sampling parity, real GGUF full 24-layer Linux sampling; Windows MSVC Release plus sampling/forward/generate suites pass. No production speedup asserted.
- [ ] R8-E12 deployment remaining: actual Instabox container cgroup quota readback, cgroup ancestor quota support, process-wide tenant CPU fair scheduling, host p50/p95 and peak-RSS certification. WSL host did not expose cpu.max/cpuset cgroup v2.
- [x] Live-slot F32 lifecycle R8-E14 and experimental opt-in paged FP16 R8-E15B implemented. Default FP32 256K cache still requires ~6.017 GiB excluding model mapping.
- R8-E12 audit: `docs/audits/2026-11-02-rudy-lfm3-r8e12-cgroup-cpu-worker-admission-audit.md`.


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
- [x] Earlier R8-E11 KV-lifecycle remediation was blocked at that time; it was subsequently **implemented and verified under R8-E14**. No claim of paged KV, FP16 KV, or 256K serving.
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
