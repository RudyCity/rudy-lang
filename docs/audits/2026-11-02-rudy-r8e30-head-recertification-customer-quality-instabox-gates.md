# Rudy Lang R8-E30 — HEAD Recertification, Synthetic Customer Quality, Instabox Observability

Date: 2026-11-02, Asia/Jakarta.
Canonical workspace: `<REPO>`, branch `master`.
**Verdict: HEAD re-build + 232/232 native suite PASS using one verified executable SHA. Exploratory Q6 synthetic first-token evaluation: 6/8 matched BF16, 2 real differences and 4 unverified because of Linux/WSL timeout. Q8 retest fixed only one of two differences; no Win32 experimental pool speed improvement. Actual Instabox release gate still NO-GO.**

## 1. HEAD and binary integrity

Shared project HEAD at snapshot: `5209b1d` (`feat(native-bitnet): bound parallel inference and Linux cgroup admission E24-E29`). A **new separate** Windows CMake/MSVC Release executable was built in `build/r8e30_head/Release/rudy_test.exe`, SHA256 `60f8ba25110898f7e3044415a8ef78a4bfc7a26594bc5e7b7caee2de41718a94`. Local workspace contains numerous pre-existing uncommitted LFM3/runtime/Python changes, so this is **a binary built from the shared dirty source worktree at HEAD**, not a demonstrated clean Git checkout of exactly the committed contents.

Verified per-suite subprocess evidence on this immutable executable:
- Suites 1..222: **222/222 PASS** in `docs/audits/2026-11-02-rudy-r8e30-head-suites-1-222.json`.
- Suites 224..232: **9/9 PASS** in `docs/audits/2026-11-02-rudy-r8e30-head-suites-224-232.json`, including full real GGUF 24-layer forward, sampling, generate, chat, upstream official traces.
- Suite 223 `testNativeInferenceSuite`: **1/1 PASS** after full BitNet 30-layer + R5, first-party KV rollback, callback abort and overflow assertions; **675.062 process CPU seconds**, explicit exit code 0 and full per-suite PASS summary. Evidence `docs/audits/2026-11-02-rudy-r8e30-head-suite223.json`.
- **All 232/232 current worktree executable suites verified PASS**, 0 missing, one identical source-built executable SHA256 `60f8ba25110898f7e3044415a8ef78a4bfc7a26594bc5e7b7caee2de41718a94`. Independent aggregate: `docs/audits/2026-11-02-rudy-r8e30-head-232-certified.json`. This certifies THIS BINARY only, not a clean checked-out committed-source rebuild.

Prior E29 232/232 was a different MSVC executable SHA `94d7479a...` and cannot certify the BitNet changes in the new shared HEAD.

## 2. Broader exploratory synthetic ID/EN quality

Added `tools/ai/lfm3_r8e30_customer_bf16_oracle.py`: twelve manually authored but realistic customer-support questions, six ID / six EN covering shipping, refunds, stock, checkout, order changes, and payment. These are synthetic prompts, **not natural or human-gold data**. Independently loaded genuine pretrained upstream LiquidAI/LFM3-1.7B BF16 (SHA256 `135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330`) with actual HF Jinja chat template/tokenizer (SHA verified), and recorded official greedy first-token IDs, top five and top-two margin. Offline PyTorch is **only oracle**, inference runtime being developed is Rudy.

Source `docs/audits/2026-11-02-rudy-r8e30-12case-official-bf16-first-token.json`.

New isolated Linux/WSL native Rudy GGUF Q6 queue: `build/r8e30_queue/rudy_lfm3_queue`, original official Q6_K file SHA256 `54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6`. This native pilot was compiled against the current uncommitted local source tree, **not against a pinned clean remote release**. Original queue fair round-robin/deadline/negative admission contract **PASS**. A **research-only opt-in** `RUDY_LFM3_RESEARCH_TRACE_PROMPT_IDS=1` was added to the pilot's source (`tools/ai/lfm3_posix_persistent_queue.c`), disabled by default; enables exact original native Rudy prompt token IDs for evaluation and must **never be enabled for production customer PII**.

### Bounded live Linux/WSL first-token results

Ran batches of four inputs in native queue, **separate process/model load per batch**, not one 12-request persistent process:

| Prompt | Original BF16 first ID | Rudy Q6 first ID | Exact prompt token IDs | Result |
|---|---:|---:|---|---|
| ID shipping | 113743 | 113743 | Yes | MATCH |
| ID refund/damaged item | 79635 | 962 | Yes | **DIVERGENCE** |
| ID stock | 113743 | 113743 | Yes | MATCH |
| ID checkout | 79635 | 79635 | Yes | MATCH |
| ID cancel/change address | 56 | 56 | Yes | MATCH |
| ID payment/status pending | 29151 | 29151 | Yes | MATCH |
| EN shipping/delayed parcel | 20315 | 92022 | Yes | **DIVERGENCE** |
| EN refund/damaged item | 49 | 49 | Yes | MATCH |

Two actual BF16 vs native Q6 first-token divergences have **near-tied official logits**:
- `id_refund` official top-two margin **0.375**; native selected BF16-ranked **#3** token `962`.
- `en_shipping` official top-two margin **0.0625**; native selected BF16-ranked **#3** token `92022`.
These are consistent with precision/quantization rank changes, but **NOT proof** of sole root cause. A mismatch in first token does not automatically imply incorrect customer-service task success.

The third group of four English prompts was **NOT completed**. An explicit 280-second bounded local Linux/WSL queue attempt (4 workers) failed with exit **124** after printing the original prompt IDs for the first English stock prompt, but before any RESULT. An isolated repeat of this prompt alone (2 workers, 190 seconds) also failed with timeout 124 after prompt tokenization. Those four cases MUST NOT count as PASS.

To investigate numerical correctness, added a separate `en_stock` case to research fixture `tests/test_suite_native_lfm3_official_trace.c` and rebuilt a separate Windows native full-model Rudy executable `build/r8e30_enstock/Release/rudy_test.exe`. The isolated same 19-token English stock prompt produced first ID **49**, exactly matching BF16, with native exit 0. But this Windows profile showed **prefill_ms=109158.317**, sample_ms=10213.344, decode_ms=2768.439; full process ~123.36 seconds. This is a **large prefill latency bottleneck**, and a Windows vs Linux non-controlled A/B cannot establish a specific single performance root cause.

Native pilot queue first two groups both finished normally (4/4 jobs, first-party single model load each, no reload, `EXIT_OK served=4 model_loads=1`), with individual process peak RSS ~**1420.91 MiB** and **1412.15 MiB** on local Linux/WSL.

Canonical **fail-closed** partial evidence:
`docs/audits/2026-11-02-rudy-r8e30-customer-12case-local-partial-quality-audit.json`: **8 completed; 6 token match; 2 genuine mismatch; 4 unverified**; status `INCOMPLETE_WITH_EXPLORATORY_DIFFERENCES`, production `NO_GO`.

New audited scripts:
- `tools/ai/lfm3_r8e30_customer_bf16_oracle.py`
- `tools/ai/lfm3_r8e30_customer_compare.py` (strict original one-load full cohort comparator, intentionally inapplicable to the three separate partial runs)
- `tools/ai/lfm3_r8e30_customer_partial_audit.py`
- `tools/ai/test_lfm3_r8e30_customer_partial_audit.py`: **10/10 PASS**, negative cases reject mismatched exact tokenizer IDs, duplicated result ordinal, wrong tenant, changed stdin, false exit, incomplete prompt-only result and forged source checkpoint SHA. `tools/ai/test_lfm3_r8e30_quant_precision_audit.py`: **7/7 PASS** with wrong source/token/tenant/exit rejection. **17/17 combined negative audit tests PASS.**

## 3. Experimental higher-precision Q8 and Windows CPU throughput

Retested BOTH of the Q6-vs-BF16 synthetic first-token differences using the original official LiquidAI Q8_0 GGUF, SHA256 `8f6b24182258205e9e01e21f1f24a1f208c1e8115578825d202ce39976af20b6`. Actual first-party native Rudy CLI queue, exact original Jinja prompt IDs and recorded first-party real GGUF results:

| Prompt | BF16 first | Rudy Q6 first | Rudy Q8 first | Outcome |
|---|---:|---:|---:|---|
| Damaged-item refund (ID) | 79635 | 962 | **79635** | Q8 fixes this targeted first-token difference |
| Delayed parcel (EN) | 20315 | 92022 | **92022** | **Q8 STILL differs** |

This is **one match out of two deliberately selected hard cases**, not a general quality improvement certification. Q8 process peak RSS on Linux/WSL ~**1811.11 MiB**, vs original Q6 scoped process peaks ~1412–1421 MiB. Direct CPU timing/RSS A/B is exploratory only (different model weights and workloads). Certificate `docs/audits/2026-11-02-rudy-r8e30-q6-vs-q8-two-divergences.json`.

Measured the same Q6 model and native `en_stock` prompt on the **same Windows test binary with four workers**:
- Legacy per-matvec worker creation: prefill **29,634.605 ms**, full wall **32.89 s**, generated token ID **49** (BF16 matched).
- Opt-in experimental Windows threadpool + bounded stack scratch: prefill **29,906.939 ms**, full wall **33.25 s**, generated token ID **49** (BF16 matched).

**No speed improvement** established from experimental threadpool+stack in this one-run controlled worker-count comparison; experimental flags stay OFF by default. Prior 2-worker run on another attempt had prefill 109,158 ms and is **not** a controlled same-worker A/B. See `docs/audits/2026-11-02-rudy-r8e30-winpool4-prefill-ab.json`. More CPU/frequency/prefill profiling required before optimization choices.

## 4. Instabox (4 vCPU / 8 GiB) production gate

The existing authenticated dashboard machine `smart-seller-vision-01` was visible in Chrome CDP and listed `Running` with **4 vCPU / 8 GiB**, but terminal remained `Reconnecting` / `The desktop did not answer`; `read_terminal` returned an unavailable xterm buffer, and an explicit safe Reconnect click did not resolve it. Metrics tab (CPU, RAM, network, disk) all showed **No data in this range**. A separate **previously registered** SuperAgent SSH project `instabox-vision` was discovered read-only, but its bounded health check failed because SSH/SFTP could not verify the remote root. No credentials, paths, permissions or SSH configuration were guessed or modified. **No shell command/benchmark was executed in Instabox**; host cgroup quota, live p50/p95, OOM and production service impact remain unverified.

## 5. Priority engineering tasks / still NO-GO

1. **COMPLETE local:** current-worktree-native 232/232 PASS from a single verified executable SHA, including latest HEAD's BitNet code. **Still required:** independently replay from a clean pinned source snapshot and frozen CI before production.
2. **Native prefill CPU throughput**: profile full prompt latency by per-layer/quantized matvec; run controlled worker=1/2/4 and Linux vs Windows with CPU/frequency/throttling monitoring; assess eliminating expensive per-projection pthread creation with a persistent bounded worker pool. Do not enable unproven optimizations globally.
3. **Independent higher-precision quality**: rerun the two divergent prompts with original Q8_0 GGUF and independent BF16; evaluate 32+/256-token forced prefixes and real answers. Synthetic first-token parity alone is insufficient.
4. **Finish four unverified English cases** using a bounded resource-aware scheduler on a properly observed host; never mark timeouts PASS. Record no-OOM and deadlines.
5. **Actual Instabox**: get a readable authenticated terminal or authorized remote project connection, then run strict cgroup v1/v2 readback and harmless scoped Q6 smoke only; verify Smart Seller health/CPU and memory budgets before/after. Do not start services, install another inference runtime, or issue commands to an unreadable terminal.
6. Original LFM Open License v1.0 commercial deployment review and source-pinned CI/regression/rollback remain necessary.

**No new worktree, no reset/stash, no automatic commit/push or changes to production Smart Seller were performed. Rudy stays the sole application/native inference runtime.**
