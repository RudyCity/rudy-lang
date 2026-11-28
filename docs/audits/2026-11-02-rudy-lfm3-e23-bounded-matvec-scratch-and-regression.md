# Rudy Lang — E23 Native LFM3 Bounded Matvec Scratch and Regression Audit

Date: 2026-11-02 (Asia/Jakarta)
Workspace: `<REPO>`; branch: `master`; HEAD observed: `898c662`.
Status: **Experimental opt-in optimization correctly implemented; speedup NOT PROVEN; suite #223 TIMEOUT after 480.25 s (inconclusive).**
Scope: Rudy native C inference only. No Smart Seller, gateway, hosting, cloud, or app changes.

## Problem and design

Native `rudy_lfm3_matvec_f32_checked` previously allocated and freed a temporary float output array on every projection. This temporary array is required to preserve transactional output publication: when tensor view or row dot computation fails, public caller output must be unchanged.

Implemented an optional stack scratch path for `rows <= 8192` (32 KiB maximum), controlled by `RUDY_LFM3_EXPERIMENTAL_STACK_SCRATCH=1`. The default remains the previous heap scratch path. More than 8192 rows always use the checked heap fallback (not a VLA). All paths maintain validation, disjoint worker output ranges, wait/join before returning, complete-result-only `memcpy`, and atomic behavior under worker failures.

To avoid paying for the 32 KiB frame under the default heap mode, `run_stack_matvec` is deliberately a separate noinline function; common `run_checked_matvec` receives externally owned scratch. The caller owns the heap allocation and frees it *after* all worker callbacks join. Neither Windows threadpool nor legacy Windows/POSIX thread branches free the scratch or publish partial output.

This is not a proven speed optimization. Avoid promoting it until controlled p50/p95 and peak-stack tests pass.

## Verification with real LFM3 GGUF

Windows MSVC Release: `cmake --build build/lfm3_f0_profile --config Release --target rudy_test --parallel 4` -> exit 0.

Model: genuine local LFM3-1.7B Q4_K_M GGUF, 1,099,627,808 bytes, 24 layers. `LFM3_REAL_GGUF_REQUIRED=1` disallows silent fixture skipping.

- Matvec 7680×2048 Q4_K: bitwise equal results across 1, 2, 4, 8 workers. Invalid arguments and truncated tensor view leave sentinel caller output unchanged.
- Stack scratch enabled + Winpool enabled: 3 concurrent callers × 3 projections each, byte-exact expected outputs, PASS.
- 128000×2048 tied output/head with stack opt-in: above 8192 threshold -> heap fallback; serial and 4-worker outputs equal; invalid zero-byte tensor view leaves caller's 128K sentinel output unchanged, PASS.
- `testNativeLFM3Suite` exited 0 under tested options.
- `git diff --check` on two touched C files passed.

## Alternating real Q4_K projection benchmark

Instrumented existing 12-iteration-per-repeat QueryPerformanceCounter benchmark, four Windows native workers, three repeats per run, order **heap → stack → heap → stack**, same 7680x2048 Q4_K matrix, no threadpool override. All runs passed exact numerical checks. Times in ms/projection:

| Run | Repetition 1 | Repetition 2 | Repetition 3 |
|---|---:|---:|---:|
| Heap A1 | 7.880467 | 7.096842 | 7.030967 |
| Stack B1 | 8.088933 | 9.264625 | 8.264942 |
| Heap A2 | 8.200850 | 8.044825 | 7.833583 |
| Stack B2 | 9.241333 | 8.336725 | 7.968292 |

Six observed repeat means: heap about **7.681 ms**, stack about **8.527 ms** (~11% slower on this workstation). Environment is a shared Windows development host without pinned CPU isolation, so this is not a stable production p95 claim. Stack scratch does reduce one explicit malloc/free pair for each qualifying matvec, but latency benefit was not observed; opt-in only.

## Wider regression on newly built MSVC Release executable

The 232 suites were partitioned into bounded ranges to isolate the earlier 180s timeout affecting suite #223.

- Suites **1–100**: PASS 100/100, rc 0, 5.859 s, log `docs/audits/2026-11-02-rudy-e23-suite-1-100.log`.
- Suites **101–222**: PASS 122/122, rc 0, 46.062 s, log `docs/audits/2026-11-02-rudy-e23-suite-101-222.log`.
- Suites **224–232**: PASS 9/9, rc 0, 132.484 s, log `docs/audits/2026-11-02-rudy-e23-suite-224-232.log`; includes all nine LFM3 tail suites.
- Suite **223** (`testNativeInferenceSuite`): separate bounded run **TIMED OUT at 480.25 seconds**, `docs/audits/2026-11-02-rudy-e23-suite-223.json` status `INCOMPLETE_OR_FAILED`, `timed_out=true`, exit_code=1 (timeout wrapper exit, not evidence of assertion failure). The long BitNet R5 generation subtest reached the P0-G1 overflow/defensive failure checks and printed multiple PASS markers, but never completed its remaining expensive repeated text-generation tests. No suite-level summary was emitted. It is **inconclusive**, not a PASS and not an assertion failure.

Thus **231/232 individual suites verified PASS** in this snapshot; not a single monolithic clean-tree 232-suite CI pass. Previous e22 timeout is not counted as a success. These results certify the tested dirty workspace build and its frozen executable, not a clean commit.

## Follow-ups / release gate

1. Investigate #223 BitNet R5 repeated CPU real-model text-generation latency. Break up diagnostic timing within that suite while preserving full real-model assertions; rerun with an appropriate bounded host resource budget. A timeout is not evidence of model correctness or an assertion failure.
2. Memory safety on POSIX (GCC/Clang, ASan/UBSan) and Windows worker failure injection for the new scratch path; shared dirty source and platform differences remain relevant.
3. Controlled CPU affinity, stable host load, memory-pressure and whole-model p50/p95 before deciding if stack option should remain; consider removing it if repeatable slowdown persists.
4. Keep original heap route and Windows thread creation route default. No broad reset/stash/clean, no worktree, no commit/push without explicit instruction.
