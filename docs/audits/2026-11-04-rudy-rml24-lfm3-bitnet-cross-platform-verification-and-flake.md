# Rudy Lang RML24 — verifikasi full BitNet 223, sanitizer, dan dependensi LFM3

**Tanggal:** 2026-11-04 WIB. **Repository:** G:/project/rudy-lang. **HEAD:** 3999440c56d607948489f3e8aeecd68b357b7f02 (`master`).
**Ruang lingkup:** audit/profiling build terisolasi, bukan release; **tidak mengubah source produk atau Git staging**, tanpa commit/push, tanpa penggantian instalasi global. Tidak membuat Git worktree baru.

## 1. Identitas source dan binary

- Windows MSVC CMake Release `rudy_test.exe` SHA256 `4319f3f482ad105f4e1a2329d2c240e2f526d3f3b1da7a776b26f2c180b94dc1`.
- Linux Ubuntu WSL GCC CMake Release `rudy_test` SHA256 `cd82511bdec62435722fc84c3f2bdf7762bf3aa12c2275735072eae7972055a0`.
- Main test binaries each register **232 suites**. Fresh RML23 Windows and Linux suite 1–222 **222/222**, suite 224–232 **9/9** with official LFM3 Q4 GGUF required; process exit 0.
- A separate SHA256 manifest captured **611 include/src/tests/quickjs/CMake source files** from the dirty working directory. RML24 recheck **0 changed files**, HEAD unchanged; manifest at ignored `build/rml23-lfm3-bitnet-audit/all-native-source-sha256.json`.
- Source manifest is a snapshot of a **dirty current working directory**. It is **not** a clean committed build, signed artifact, or comprehensive transitive build environment proof.

## 2. Native BitNet full suite 223

### Windows full suite

Original full Windows suite 223 ran **R0–R5** on the real 1.2-GiB BitNet I2_S GGUF: **40 `[PASS]`, zero `[FAIL]`, zero `[SKIP]`**, full independent runner footer `ALL 1 TEST SUITES PASSED SUCCESSFULLY`, all R5 trace stage markers including abort and overflow complete.

Original Windows receipt `build/rml23-lfm3-bitnet-audit/windows-suite223-full.exit.json` unfortunately had `exit_code: null`. Root cause was confirmed by a **sentinel child process exiting 7**: PowerShell 5.1 `Start-Process` with redirected stdout/stderr and separate `.WaitForExit()` yields an empty ExitCode, while **`Start-Process -Wait -PassThru` returns the numeric 7**. No retroactive zero was invented. New verified harness is `build/rml23-lfm3-bitnet-audit/rml24_run223_windows_verified.ps1`; report its numeric result from the new receipt only.

### Linux full suite

- Initial full suite run under `/mnt/g/project/rudy-lang` was **not completed**: the binary blocked on DrvFS disk paging (`p9_client_rpc`, approximately 600k reads / ~786k voluntary context switches, `D` sleep). Only the exact process launched by this audit was SIGTERM'd after PID/CWD/command identity verification, with **exit 143** recorded. This is **not** a BitNet model assertion failure.
- Model bytes were copied **read-only** to WSL native ext4 in `/tmp/rml24-bitnet-fixture/models/ggml-model-i2_s.gguf`, and original vs copied model SHA256 verified **equal**: `4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162`. No model/fixture in user repo was overwritten. WSL ext4 scratch is a model fixture, **not a Git worktree**.
- **Full native Linux suite 223 PASS, exit code independently recorded as numeric `0`, wall 218 seconds, R0–R5 actual real model, zero SKIP**. Source binary SHA matches the Linux 231-suite runner. Raw receipt `build/rml23-lfm3-bitnet-audit/linux-suite223-ext4-full.exit.json`; raw stdout/stderr adjacent.
- Consequently **232 of 232 registered Linux suites passed in three disjoint runs on the same SHA**: 1–222, full 223, 224–232. Suite 1–222 was additionally reconciled by two Linux mini-runs because the first log lost early suite PASS lines; 222 distinct suite names matched exact Windows suite names. This is **a local dirty-source, three-process 232/232 regression proof**, **not clean CI** and not an Instabox 4vCPU/8GiB certification.

## 3. Negative finding: intermiten konkurensi KV cache

On the same unmodified Linux test binary and checksum-matched model from ext4, diagnostic core partition first failed (exit **6**):

    tests/test_suite_native_inference.c:1978: assertion `main_resets_succeeded > 0`

Three subsequent *separate* identical core runs passed (**3/3**). This variation cannot be suppressed by citing the passing full suite. The test has unsynchronized cross-thread **`volatile int`** start/stop flags (`SameCacheContentionCtx`) and an assertion requiring the main thread to succeed during a fixed 200-iteration contest while `sched_yield()` is not a fairness guarantee. These are plausible nondeterministic scheduling / C11 data-race defects. The failure does **not** by itself distinguish a flaky test from an underlying KV cache fairness issue.

**Required remediation:** use real C11 atomics or platform primitives for cross-thread start/stop, explicitly coordinate both participants, and replace a scheduler-dependent `main_resets_succeeded > 0` with deterministic liveness/recovery criteria. Preserve fail-atomic reset and conflict rejection assertions; rerun repeat/stress and TSAN where supported. Do **not** loosen the assertion merely to hide a real runtime fairness bug.

## 4. Independent BitNet and LFM3 verification

- Linux BitNet cgroup v1/v2 quota cache + 50-ms change cases PASS with **ASan+UBSan**.
- Linux BitNet I2_S POSIX matvec worker budgets 1/2/4, fail-injection, 1/2/4/8-client contention and output parity PASS with **ASan+UBSan**.
- Linux LFM3 policy smoke **53 synthetic parse/affinity vectors PASS with ASan+UBSan**. However process worker capacity is captured at initialization; dynamic cgroup changes require an explicit refresh policy and deeper tests.
- BitNet real-model Indonesian 30-layer forward native Windows-vs-Linux **top-10 IDs exact (10/10 for I8_S and FP32)**. I8_S top-10 logit maxabs `0`; FP32 maxabs `~5e-6`. This is a cross-Rudy backend comparison, **not** independent BF16 quality proof.
- LFM3 original Q4_K_M Windows/Linux 8/8 greedy IDs exact with top-1 logit maxabs `5.7e-6`, on separately recorded native traces. No general quality-release claim.
- **LFM3 quality release remains FAIL:** historical locked E33-F top1 Q6_K **9/12** and Q8_0 **9/12**, required minimum **10/12**. No human-independent gold; no threshold adjustment.

## 5. Commit / Git source closure / release status

Static source check walked **261 CMake source references**. Working source exists, but `src/ai/native/lfm3_kv_fp16.c` is untracked by Git. Header dependency check also requires two untracked headers: `include/rudy/ai/native/lfm3_kv_fp16.h` and `include/rudy/ai/native/cpu/lfm3_worker_policy.h`. They **must** be included in the scoped LFM3 commit for clean-checkout consistency.

Note: `git worktree list` shows an **already-existing** `.kilo/worktrees/spangle-hoverfly` outside this audit; the auditor did not create, enter, or modify it. Do not delete other agents' worktrees.

**Production verdict: NO-GO.** This decision is independent of the positive 232-suite Linux regression because the concurrency stress flake, clean-checkout packaging gap, LFM3 quality gate and actual target-host p95 / memory / fairness certification remain unresolved. The developer-installed Windows CLI was not changed by this audit.

### Evidence references

- `docs/audits/2026-11-04-rudy-rml23-lfm3-bitnet-fresh-build-audit-evidence.json` — 231-suite Windows/Linux source-bound baseline.
- `docs/audits/2026-11-04-rudy-rml24-lfm3-bitnet-verification-evidence.json` — full Linux 223 exit0, Windows original null exit, sanitizer, source closure, negative flake.
- `build/rml23-lfm3-bitnet-audit/source-closure.json` — clean checkout missing-file inventory.
- `build/rml23-lfm3-bitnet-audit/linux-ext4-core-smoke.log` — raw Linux failed assertion, retained.
- `build/rml23-lfm3-bitnet-audit/linux-ext4-core-repeat-{1,2,3}.log` — raw diagnostic passing repeats.
- `build/rml23-lfm3-bitnet-audit/linux-suite223-ext4-full.stdout.log` and `.exit.json` — raw numeric exit 0 full suite.
- `build/rml23-lfm3-bitnet-audit/windows-suite223-full.stdout.log` and `.exit.json` — original Windows full suite, missing numeric exit preserved.

---

## 6. Final RML24 cross-OS numeric-exit certificate

**Verified 2026-11-04.** The second full Windows native suite 223 used the fixed `Start-Process -Wait -PassThru` launcher and independently recorded **numeric exit code 0**. Raw stdout: **40 [PASS], 0 [FAIL], 0 [SKIP]**, complete native R0-R5 assertion summary and successful test runner footer. Binary SHA256 `4319f3f482ad105f4e1a2329d2c240e2f526d3f3b1da7a776b26f2c180b94dc1`. Earlier null-exit Windows receipt is preserved.

**Windows 232/232 suites PASS** across disjoint 1–222, full 223, 224–232 runs with the same fresh built SHA256 binary. **Linux 232/232 suites PASS** across the same three ranges using fresh WSL binary SHA256 `cd82511bdec62435722fc84c3f2bdf7762bf3aa12c2275735072eae7972055a0`. Each full 223 run logged 40 native PASS markers and numeric exit code 0.

Source SHA manifest of **611 source/header files** verified **0 drift**. This is a **scoped, local dirty-source 232/232 regression proof**, not clean-checkout CI, not one monolithic 232-suite process, and not production release certification.

**Final immutable certificate:** `docs/audits/2026-11-04-rudy-rml24-final-dual-os-regression-certificate.json` with status `PASS_SCOPED_232_BOTH_OS`.

**Negative evidence remains:** first independent WSL ext4 BitNet core run failed `main_resets_succeeded > 0`, three reruns passed; concurrency fairness/test synchronization is not reliably certified. E33-F locked LFM3 Q6_K/Q8_0 top1 each **9/12 FAIL** against minimum 10/12. Three LFM3 build dependencies remain untracked; Instabox 4-vCPU/8-GiB p95 and fairness not certified. **Technical and model production release remain NO-GO.** No new Git worktree was created, no commit/push, no global installation change.
